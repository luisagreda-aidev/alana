//! ALANA 0.5: Weightless, zero-FLOP, strictly causal byte-level generative language model
//! (8-bit hierarchical binary decomposition, 12 multiscale byte+word+episodic LOBO channels,
//! pure-integer log-odds features, specialized discrete bit-circuits), plus native Rust controls:
//!   1. True Interpolated Modified Kneser-Ney byte n-gram (Order 6, Chen & Goodman 1999)
//!   2. Weighted Floating-Point Online Logistic Bit-Mixer (AdaGrad over the EXACT same 12 channels)
use std::collections::VecDeque;

use crate::circuits::{train_classic_forest, train_oblivious_forest, ClassicTree, ObliviousTree, UNIT};
use crate::corpus::DocText;
use crate::hash_sha::{FastMap, Rng64};

pub const EP05_CAP: usize = 4096;
pub const N_CHANNELS_05: usize = 12; // 10 global (ord0..ord6, skip1, word_cur, word_prev) + 2 episodic
pub const N_FEATS_05: usize = 4 + N_CHANNELS_05 * 7 + 2 * 8; // 4 + 84 + 16 = 104 u8 features

/// Compact exact-LOBO bit counter (16 bytes): counts + 29-block presence bitmasks.
#[derive(Clone, Copy, Debug, Default)]
pub struct BitRec {
    pub c0: u32,
    pub c1: u32,
    pub mask0: u32,
    pub mask1: u32,
}

impl BitRec {
    #[inline(always)]
    pub fn add(&mut self, bit: u8, block_id: usize) {
        let bm = 1u32 << (block_id as u32 & 31);
        if bit == 0 {
            self.c0 += 1;
            self.mask0 |= bm;
        } else {
            self.c1 += 1;
            self.mask1 |= bm;
        }
    }

    #[inline(always)]
    pub fn lobo(self, block_id: usize, bc0: u32, bc1: u32) -> (u32, u32, u32, u32) {
        let keep_mask = !(1u32 << (block_id as u32 & 31));
        let c0 = self.c0 - bc0;
        let c1 = self.c1 - bc1;
        let b0 = (self.mask0 & keep_mask).count_ones();
        let b1 = (self.mask1 & keep_mask).count_ones();
        (c0, c1, b0, b1)
    }

    #[inline(always)]
    pub fn full(self) -> (u32, u32, u32, u32) {
        (self.c0, self.c1, self.mask0.count_ones(), self.mask1.count_ones())
    }
}

#[inline(always)]
fn hash_u64_mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline(always)]
fn hash_bytes_pstate(bytes: &[u8], pstate: u8) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ ((pstate as u64).wrapping_mul(0x9e3779b97f4a7c15));
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    hash_u64_mix(h)
}

#[inline(always)]
fn hash_pair_pstate(a: u64, b: u64, pstate: u8) -> u64 {
    let h = a
        .wrapping_mul(0x9e3779b97f4a7c15)
        ^ b.rotate_left(23).wrapping_mul(0xbf58476d1ce4e5b9)
        ^ (pstate as u64).wrapping_mul(0x94d049bb133111eb);
    hash_u64_mix(h)
}

#[inline(always)]
fn ascii_lower_byte(b: u8) -> u8 {
    if b.is_ascii_uppercase() { b + 32 } else { b }
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80
}

#[inline(always)]
fn byte_class(b: u8) -> u8 {
    match b {
        0 | b'\n' | b'\r' => 0,
        b' ' | b'\t' => 1,
        b'0'..=b'9' => 2,
        b'A'..=b'Z' => 3,
        b'a' | b'e' | b'i' | b'o' | b'u' => 4,
        b'a'..=b'z' => 5,
        0x80..=0xFF => 6,
        _ => 7,
    }
}

/// Streaming O(1)-per-byte causal context tracker.
#[derive(Clone, Debug)]
pub struct CausalState {
    pub hist: [u8; 8], // hist[7] = b[t-1], ..., hist[0] = b[t-8]
    pub len: usize,
    pub cur_word_hash: u64,
    pub cur_word_len: usize,
    pub prev_word_hash: u64,
    pub prev2_word_hash: u64,
}

impl CausalState {
    pub fn new() -> Self {
        Self {
            hist: [0u8; 8],
            len: 0,
            cur_word_hash: 0xcbf29ce484222325,
            cur_word_len: 0,
            prev_word_hash: 1,
            prev2_word_hash: 2,
        }
    }

    #[inline(always)]
    pub fn push_byte(&mut self, b: u8) {
        self.hist.copy_within(1..8, 0);
        self.hist[7] = b;
        self.len += 1;
        if is_word_byte(b) {
            let lb = ascii_lower_byte(b);
            self.cur_word_hash = (self.cur_word_hash ^ lb as u64).wrapping_mul(0x100000001b3);
            self.cur_word_len += 1;
        } else if self.cur_word_len > 0 {
            self.prev2_word_hash = self.prev_word_hash;
            self.prev_word_hash = hash_u64_mix(self.cur_word_hash ^ (self.cur_word_len as u64));
            self.cur_word_hash = 0xcbf29ce484222325;
            self.cur_word_len = 0;
        }
    }

    /// Compute keys for 8 hashed global channels + 2 episodic channels:
    /// [0..8]: ord2, ord3, ord4, ord5, ord6, skip1, word_cur, word_prev_cur
    /// [8..10]: ep_ord3, ep_ord5
    #[inline(always)]
    pub fn keys(&self, pstate: u8) -> [u64; 10] {
        let ord2 = ((self.hist[6] as u64) << 16) | ((self.hist[7] as u64) << 8) | (pstate as u64);
        let ord3 = ((self.hist[5] as u64) << 24) | ord2;
        let ord4 = ((self.hist[4] as u64) << 32) | ord3;
        let ord5 = ((self.hist[3] as u64) << 40) | ord4;
        let ord6 = hash_bytes_pstate(&self.hist[2..8], pstate);
        let skip1 = ((self.hist[5] as u64) << 16) | ((self.hist[6] as u64) << 8) | (pstate as u64);
        let w_cur = hash_pair_pstate(self.cur_word_hash, self.cur_word_len as u64, pstate);
        let w_prev = hash_pair_pstate(self.prev_word_hash, self.cur_word_hash, pstate);
        [ord2, ord3, ord4, ord5, ord6, skip1, w_cur, w_prev, ord3, ord5]
    }
}

/// Strictly causal bounded per-document episodic byte cache (FIFO <= EP05_CAP entries per scale).
#[derive(Clone, Debug)]
pub struct EpisodicBitCache {
    pub cap: usize,
    pub m3: FastMap<u64, (u32, u32)>,
    pub q3: VecDeque<u64>,
    pub m5: FastMap<u64, (u32, u32)>,
    pub q5: VecDeque<u64>,
}

impl EpisodicBitCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            m3: FastMap::default(),
            q3: VecDeque::with_capacity(cap + 1),
            m5: FastMap::default(),
            q5: VecDeque::with_capacity(cap + 1),
        }
    }

    #[inline(always)]
    pub fn get3(&self, k: u64) -> (u32, u32) {
        self.m3.get(&k).copied().unwrap_or((0, 0))
    }

    #[inline(always)]
    pub fn get5(&self, k: u64) -> (u32, u32) {
        self.m5.get(&k).copied().unwrap_or((0, 0))
    }

    #[inline(always)]
    pub fn record(&mut self, k3: u64, k5: u64, bit: u8) {
        Self::insert_one(&mut self.m3, &mut self.q3, self.cap, k3, bit);
        Self::insert_one(&mut self.m5, &mut self.q5, self.cap, k5, bit);
    }

    #[inline(always)]
    fn insert_one(map: &mut FastMap<u64, (u32, u32)>, q: &mut VecDeque<u64>, cap: usize, k: u64, bit: u8) {
        if let Some(entry) = map.get_mut(&k) {
            if bit == 0 { entry.0 += 1; } else { entry.1 += 1; }
            return;
        }
        if map.len() >= cap {
            if let Some(old) = q.pop_front() {
                map.remove(&old);
            }
        }
        let val = if bit == 0 { (1, 0) } else { (0, 1) };
        map.insert(k, val);
        q.push_back(k);
    }
}

/// Global multiscale exact-LOBO bit memory (ord0 & ord1 direct-indexed arrays, zero hashing!).
pub struct BitMemory05 {
    pub ord0: Vec<BitRec>,                // 256
    pub ord1: Vec<BitRec>,                // 65536
    pub maps: [FastMap<u64, BitRec>; 8],  // ord2, ord3, ord4, ord5, ord6, skip1, word_cur, word_prev_cur
}

impl BitMemory05 {
    pub fn new() -> Self {
        Self {
            ord0: vec![BitRec::default(); 256],
            ord1: vec![BitRec::default(); 65536],
            maps: std::array::from_fn(|_| FastMap::default()),
        }
    }

    pub fn learn_docs(&mut self, docs: &[DocText]) {
        for doc in docs {
            let block_id = doc.doc_id;
            let mut st = CausalState::new();
            for &b in &doc.bytes {
                let prev_b = st.hist[7] as usize;
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    self.ord0[pstate as usize].add(bit, block_id);
                    self.ord1[(prev_b << 8) | (pstate as usize)].add(bit, block_id);
                    let ks = st.keys(pstate);
                    for ch in 0..8 {
                        self.maps[ch].entry(ks[ch]).or_default().add(bit, block_id);
                    }
                }
                st.push_byte(b);
            }
        }
    }

    pub fn total_entries(&self) -> usize {
        256 + 65536 + self.maps.iter().map(|m| m.len()).sum::<usize>()
    }
}

struct BlockLocalCounts {
    ord0: Vec<(u32, u32)>,
    ord1: Vec<(u32, u32)>,
    maps: [FastMap<u64, (u32, u32)>; 8],
}

impl BlockLocalCounts {
    fn from_doc(doc: &DocText) -> Self {
        let mut ord0 = vec![(0u32, 0u32); 256];
        let mut ord1 = vec![(0u32, 0u32); 65536];
        let mut maps: [FastMap<u64, (u32, u32)>; 8] = std::array::from_fn(|_| FastMap::default());
        let mut st = CausalState::new();
        for &b in &doc.bytes {
            let prev_b = st.hist[7] as usize;
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                if bit == 0 {
                    ord0[pstate as usize].0 += 1;
                    ord1[(prev_b << 8) | (pstate as usize)].0 += 1;
                } else {
                    ord0[pstate as usize].1 += 1;
                    ord1[(prev_b << 8) | (pstate as usize)].1 += 1;
                }
                let ks = st.keys(pstate);
                for ch in 0..8 {
                    let e = maps[ch].entry(ks[ch]).or_insert((0, 0));
                    if bit == 0 { e.0 += 1; } else { e.1 += 1; }
                }
            }
            st.push_byte(b);
        }
        Self { ord0, ord1, maps }
    }
}

#[inline(always)]
fn bucket(n: u32) -> u8 {
    if n < 16 {
        n as u8
    } else {
        let bits = 32 - n.leading_zeros();
        (11 + bits).min(255) as u8
    }
}

/// Pure-integer logarithmic log-odds bucket in [0..=254] (128 = 50/50, 255 = unseen).
/// Gives exact logarithmic resolution near p=0.99, 0.999, 0.9999 with ZERO floating-point ops!
#[inline(always)]
fn int_logit(c0: u32, c1: u32) -> u8 {
    let tot = c0 + c1;
    if tot == 0 {
        return 255;
    }
    if c1 >= c0 {
        let ratio = (((c1 as u64) * 32) / ((c0 as u64) + 1)).min(u32::MAX as u64) as u32;
        (128 + bucket(ratio).min(126)) as u8
    } else {
        let ratio = (((c0 as u64) * 32) / ((c1 as u64) + 1)).min(u32::MAX as u64) as u32;
        (128u8).saturating_sub(bucket(ratio).min(127))
    }
}

#[inline(always)]
fn write_bit_chan(c0: u32, c1: u32, b0: u32, b1: u32, dst: &mut [u8]) {
    let tot = c0 + c1;
    let btot = b0 + b1;
    if tot == 0 {
        dst[0] = 0;
        dst[1] = 0;
        dst[2] = 255; // unseen sentinel (> 200)
        dst[3] = 255; // int_logit unseen sentinel
        dst[4] = 255;
        dst[5] = 0;
        dst[6] = 0;
    } else {
        dst[0] = bucket(tot);
        dst[1] = bucket(btot);
        dst[2] = ((200 * c1 as u64) / tot as u64) as u8;
        dst[3] = int_logit(c0, c1);
        dst[4] = if btot == 0 { 255 } else { ((200 * b1 as u64) / btot as u64) as u8 };
        dst[5] = if c1 == tot { 2 } else if c0 == tot { 1 } else { 0 };
        dst[6] = bucket(c0.min(c1));
    }
}

#[inline(always)]
fn encode_features_05(
    bit_pos: u8,
    pstate: u8,
    st: &CausalState,
    chans: &[(u32, u32, u32, u32); N_CHANNELS_05],
    out: &mut [u8; N_FEATS_05],
) {
    out[0] = bit_pos;
    out[1] = pstate;
    out[2] = byte_class(st.hist[7]);
    out[3] = st.cur_word_len.min(32) as u8;

    for i in 0..N_CHANNELS_05 {
        let (c0, c1, b0, b1) = chans[i];
        write_bit_chan(c0, c1, b0, b1, &mut out[4 + 7 * i..4 + 7 * (i + 1)]);
    }

    // Backoff summary 1: highest matching byte order [ord6(6)..ord0(0)] with tot >= 1
    let mut best_ord = 0usize;
    for ord in (0..=6).rev() {
        if chans[ord].0 + chans[ord].1 >= 1 {
            best_ord = ord;
            break;
        }
    }
    let (c0, c1, b0, b1) = chans[best_ord];
    let base1 = 4 + 7 * N_CHANNELS_05;
    out[base1] = best_ord as u8;
    write_bit_chan(c0, c1, b0, b1, &mut out[base1 + 1..base1 + 8]);

    // Backoff summary 2: highest matching byte order with solid support (tot >= 4)
    let mut solid_ord = 0usize;
    for ord in (0..=6).rev() {
        if chans[ord].0 + chans[ord].1 >= 4 {
            solid_ord = ord;
            break;
        }
    }
    let (c0, c1, b0, b1) = chans[solid_ord];
    let base2 = base1 + 8;
    out[base2] = solid_ord as u8;
    write_bit_chan(c0, c1, b0, b1, &mut out[base2 + 1..base2 + 8]);
}

#[inline(always)]
fn read_channels_test(
    mem: &BitMemory05,
    st: &CausalState,
    ep: &EpisodicBitCache,
    pstate: u8,
    use_episodic: bool,
) -> [(u32, u32, u32, u32); N_CHANNELS_05] {
    let prev_b = st.hist[7] as usize;
    let ks = st.keys(pstate);
    let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_05];
    chans[0] = mem.ord0[pstate as usize].full();
    chans[1] = mem.ord1[(prev_b << 8) | (pstate as usize)].full();
    for ch in 0..8 {
        chans[2 + ch] = mem.maps[ch].get(&ks[ch]).copied().unwrap_or_default().full();
    }
    if use_episodic {
        let (e3_0, e3_1) = ep.get3(ks[8]);
        let (e5_0, e5_1) = ep.get5(ks[9]);
        chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
        chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
    }
    chans
}

#[inline(always)]
fn read_channels_lobo(
    mem: &BitMemory05,
    local: Option<&BlockLocalCounts>,
    block_id: usize,
    st: &CausalState,
    ep: &EpisodicBitCache,
    pstate: u8,
    use_episodic: bool,
) -> [(u32, u32, u32, u32); N_CHANNELS_05] {
    let prev_b = st.hist[7] as usize;
    let ks = st.keys(pstate);
    let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_05];
    if let Some(loc) = local {
        let (bc0, bc1) = loc.ord0[pstate as usize];
        chans[0] = mem.ord0[pstate as usize].lobo(block_id, bc0, bc1);
        let (bc0, bc1) = loc.ord1[(prev_b << 8) | (pstate as usize)];
        chans[1] = mem.ord1[(prev_b << 8) | (pstate as usize)].lobo(block_id, bc0, bc1);
        for ch in 0..8 {
            let g = mem.maps[ch].get(&ks[ch]).copied().unwrap_or_default();
            let (bc0, bc1) = loc.maps[ch].get(&ks[ch]).copied().unwrap_or((0, 0));
            chans[2 + ch] = g.lobo(block_id, bc0, bc1);
        }
    } else {
        chans[0] = mem.ord0[pstate as usize].full();
        chans[1] = mem.ord1[(prev_b << 8) | (pstate as usize)].full();
        for ch in 0..8 {
            chans[2 + ch] = mem.maps[ch].get(&ks[ch]).copied().unwrap_or_default().full();
        }
    }
    if use_episodic {
        let (e3_0, e3_1) = ep.get3(ks[8]);
        let (e5_0, e5_1) = ep.get5(ks[9]);
        chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
        chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
    }
    chans
}

pub struct BitDataset05 {
    pub xs: [Vec<u8>; 8],
    pub ys: [Vec<u8>; 8],
}

pub fn extract_bit_dataset(
    mem: &BitMemory05,
    docs: &[DocText],
    use_episodic: bool,
    use_lobo: bool,
    stride: usize,
) -> BitDataset05 {
    let mut xs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut ys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut global_bit_idx = 0usize;
    let mut row_buf = [0u8; N_FEATS_05];

    for doc in docs {
        let local = if use_lobo {
            Some(BlockLocalCounts::from_doc(doc))
        } else {
            None
        };
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP05_CAP);
        for &b in &doc.bytes {
            let mut ep_updates = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_updates[k as usize] = (ks[8], ks[9], bit);
                if global_bit_idx % stride == 0 {
                    let chans = read_channels_lobo(
                        mem,
                        local.as_ref(),
                        doc.doc_id,
                        &st,
                        &ep,
                        pstate,
                        use_episodic,
                    );
                    encode_features_05(k, pstate, &st, &chans, &mut row_buf);
                    xs[k as usize].extend_from_slice(&row_buf);
                    ys[k as usize].push(bit);
                }
                global_bit_idx += 1;
            }
            if use_episodic {
                for &(k3, k5, bit) in &ep_updates {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(b);
        }
    }
    BitDataset05 { xs, ys }
}

pub enum BitForests {
    Oblivious([Vec<ObliviousTree>; 8]),
    Classic([Vec<ClassicTree>; 8]),
}

/// Borrowed-memory ALANA 0.5 circuits so multiple models/ablations share ONE BitMemory05 cleanly!
pub struct Alana05Circuits {
    pub forests: BitForests,
    pub use_episodic: bool,
}

#[derive(Clone, Debug)]
pub struct LmEvalMetrics {
    pub bytes: usize,
    pub bpb: f64,
    pub bpb_selective_80: f64,
    pub bpb_selective_90: f64,
    pub high_conf_acc: f64,
    #[allow(dead_code)]
    pub elapsed_ms: f64,
    pub bytes_per_sec: f64,
    pub doc_bits_bytes: Vec<(f64, usize)>,
}

impl Alana05Circuits {
    pub fn train_from_dataset(
        ds: &BitDataset05,
        use_episodic: bool,
        use_oblivious: bool,
        n_trees: usize,
        depth: usize,
        min_leaf: usize,
        max_features: usize,
        seed: u64,
    ) -> Self {
        let forests = if use_oblivious {
            let arr: [Vec<ObliviousTree>; 8] = std::array::from_fn(|k| {
                train_oblivious_forest(
                    &ds.xs[k], &ds.ys[k], ds.ys[k].len(), N_FEATS_05, 1,
                    n_trees, depth, min_leaf, max_features, seed + (k as u64) * 1000,
                )
            });
            BitForests::Oblivious(arr)
        } else {
            let arr: [Vec<ClassicTree>; 8] = std::array::from_fn(|k| {
                train_classic_forest(
                    &ds.xs[k], &ds.ys[k], ds.ys[k].len(), N_FEATS_05, 1,
                    n_trees, depth, min_leaf, max_features, seed + (k as u64) * 1000,
                )
            });
            BitForests::Classic(arr)
        };
        Self { forests, use_episodic }
    }

    #[inline(always)]
    pub fn predict_bit_int(&self, k: u8, row: &[u8; N_FEATS_05]) -> u64 {
        let p = match &self.forests {
            BitForests::Oblivious(fs) => {
                let trees = &fs[k as usize];
                let mut sum = 0u64;
                for t in trees {
                    sum += t.fire(row);
                }
                sum / (trees.len() as u64)
            }
            BitForests::Classic(fs) => {
                let trees = &fs[k as usize];
                let mut sum = 0u64;
                for t in trees {
                    sum += t.fire(row);
                }
                sum / (trees.len() as u64)
            }
        };
        p.clamp(1, UNIT - 1)
    }

    pub fn byte_distribution(
        &self,
        mem: &BitMemory05,
        st: &CausalState,
        ep: &EpisodicBitCache,
    ) -> ([f64; 256], [u64; 256]) {
        let mut node_p1 = [0u64; 256];
        let mut row_buf = [0u8; N_FEATS_05];
        for k in 0..8u8 {
            let start = 1usize << k;
            let end = 1usize << (k + 1);
            for pstate in start..end {
                let chans = read_channels_test(mem, st, ep, pstate as u8, self.use_episodic);
                encode_features_05(k, pstate as u8, st, &chans, &mut row_buf);
                node_p1[pstate] = self.predict_bit_int(k, &row_buf);
            }
        }
        let mut probs = [0.0f64; 256];
        let inv_u = 1.0 / (UNIT as f64);
        for b in 0..256usize {
            let mut p = 1.0f64;
            for k in 0..8u8 {
                let pstate = (1usize << k) | (b >> (8 - k));
                let bit = (b >> (7 - k)) & 1;
                let p1 = node_p1[pstate];
                let pb = if bit == 1 { p1 } else { UNIT - p1 };
                p *= (pb as f64) * inv_u;
            }
            probs[b] = p;
        }
        (probs, node_p1)
    }

    pub fn evaluate_docs(&self, mem: &BitMemory05, docs: &[DocText]) -> LmEvalMetrics {
        let t0 = std::time::Instant::now();
        let mut total_bits = 0.0f64;
        let mut total_bytes = 0usize;
        let mut doc_bits_bytes: Vec<(f64, usize)> = Vec::with_capacity(docs.len());
        let mut byte_losses_and_margins: Vec<(f64, i64)> = Vec::new();
        let mut bit_margins_correct: Vec<(i64, u8)> = Vec::new();
        let mut row_buf = [0u8; N_FEATS_05];
        let log2_unit = (UNIT as f64).log2();

        for doc in docs {
            let mut doc_bits = 0.0f64;
            let mut st = CausalState::new();
            let mut ep = EpisodicBitCache::new(EP05_CAP);
            for &b in &doc.bytes {
                let mut byte_loss = 0.0f64;
                let mut byte_margin_sum = 0i64;
                let mut ep_updates = [(0u64, 0u64, 0u8); 8];
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep_updates[k as usize] = (ks[8], ks[9], bit);
                    let chans = read_channels_test(mem, &st, &ep, pstate, self.use_episodic);
                    encode_features_05(k, pstate, &st, &chans, &mut row_buf);
                    let p1 = self.predict_bit_int(k, &row_buf);
                    let p_true = if bit == 1 { p1 } else { UNIT - p1 };
                    let loss = log2_unit - (p_true as f64).log2();
                    byte_loss += loss;
                    let margin = ((2 * p1 as i64) - (UNIT as i64)).abs();
                    byte_margin_sum += margin;
                    let pred = if p1 * 2 >= UNIT { 1u8 } else { 0u8 };
                    bit_margins_correct.push((margin, (pred == bit) as u8));
                }
                doc_bits += byte_loss;
                total_bits += byte_loss;
                total_bytes += 1;
                byte_losses_and_margins.push((byte_loss, byte_margin_sum));
                if self.use_episodic {
                    for &(k3, k5, bit) in &ep_updates {
                        ep.record(k3, k5, bit);
                    }
                }
                st.push_byte(b);
            }
            doc_bits_bytes.push((doc_bits, doc.bytes.len()));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let bpb = total_bits / (total_bytes.max(1) as f64);

        byte_losses_and_margins.sort_by(|a, b| b.1.cmp(&a.1));
        let k80 = ((total_bytes as f64) * 0.80).round().max(1.0) as usize;
        let k90 = ((total_bytes as f64) * 0.90).round().max(1.0) as usize;
        let bpb_sel_80 = byte_losses_and_margins[..k80].iter().map(|x| x.0).sum::<f64>() / (k80 as f64);
        let bpb_sel_90 = byte_losses_and_margins[..k90].iter().map(|x| x.0).sum::<f64>() / (k90 as f64);

        bit_margins_correct.sort_by(|a, b| b.0.cmp(&a.0));
        let kb80 = ((bit_margins_correct.len() as f64) * 0.80).round().max(1.0) as usize;
        let hc_acc = bit_margins_correct[..kb80].iter().map(|x| x.1 as usize).sum::<usize>() as f64
            / (kb80 as f64);

        LmEvalMetrics {
            bytes: total_bytes,
            bpb,
            bpb_selective_80: bpb_sel_80,
            bpb_selective_90: bpb_sel_90,
            high_conf_acc: hc_acc,
            elapsed_ms,
            bytes_per_sec: (total_bytes as f64) / (elapsed_ms / 1000.0).max(1e-9),
            doc_bits_bytes,
        }
    }

    pub fn generate(
        &self,
        mem: &BitMemory05,
        prompt: &str,
        max_bytes: usize,
        temperature: f64,
        top_p: f64,
        seed: u64,
    ) -> GenerationOutput {
        let t0 = std::time::Instant::now();
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP05_CAP);
        for &b in prompt.as_bytes() {
            let mut ep_updates = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_updates[k as usize] = (ks[8], ks[9], bit);
            }
            if self.use_episodic {
                for &(k3, k5, bit) in &ep_updates {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(b);
        }

        let mut rng = Rng64::new(seed);
        let mut gen_bytes: Vec<u8> = Vec::with_capacity(max_bytes);
        let mut byte_entropies: Vec<f64> = Vec::with_capacity(max_bytes);
        let mut byte_top_probs: Vec<f64> = Vec::with_capacity(max_bytes);

        for _ in 0..max_bytes {
            let (probs, _) = self.byte_distribution(mem, &st, &ep);
            let mut entropy = 0.0f64;
            let mut max_p = 0.0f64;
            for &p in &probs {
                if p > 1e-12 {
                    entropy -= p * p.log2();
                }
                if p > max_p {
                    max_p = p;
                }
            }
            let mut weighted: Vec<(usize, f64)> = (0..256)
                .map(|b| (b, probs[b].max(1e-12).powf(1.0 / temperature)))
                .collect();
            weighted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let sum_all: f64 = weighted.iter().map(|x| x.1).sum();
            let mut cut = 0usize;
            let mut cum = 0.0f64;
            for (i, &(_, w)) in weighted.iter().enumerate() {
                cum += w / sum_all;
                cut = i + 1;
                if cum >= top_p {
                    break;
                }
            }
            let nuc_sum: f64 = weighted[..cut].iter().map(|x| x.1).sum();
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            let mut acc = 0.0f64;
            let mut chosen = weighted[0].0 as u8;
            for &(b, w) in &weighted[..cut] {
                acc += w / nuc_sum;
                if u <= acc {
                    chosen = b as u8;
                    break;
                }
            }

            let mut ep_updates = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((chosen as u16) >> (8 - k))) as u8;
                let bit = (chosen >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_updates[k as usize] = (ks[8], ks[9], bit);
            }
            if self.use_episodic {
                for &(k3, k5, bit) in &ep_updates {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(chosen);
            gen_bytes.push(chosen);
            byte_entropies.push(entropy);
            byte_top_probs.push(max_p);
            if chosen == b'\n' && gen_bytes.len() >= 45 {
                break;
            }
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let text = String::from_utf8_lossy(&gen_bytes).into_owned();
        GenerationOutput {
            prompt: prompt.to_string(),
            generated: text,
            bytes: gen_bytes,
            byte_entropies,
            byte_top_probs,
            elapsed_ms,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerationOutput {
    pub prompt: String,
    pub generated: String,
    pub bytes: Vec<u8>,
    pub byte_entropies: Vec<f64>,
    pub byte_top_probs: Vec<f64>,
    pub elapsed_ms: f64,
}

// ============================================================================
// CONTROL 1: True Interpolated Modified Kneser-Ney Byte n-gram (Order 6)
// ============================================================================

#[derive(Clone, Debug, Default)]
struct KnNode {
    total: u32,
    n1: u32,
    n2: u32,
    n3p: u32,
    counts: Vec<(u8, u32)>,
}

impl KnNode {
    fn inc(&mut self, b: u8) {
        self.total += 1;
        for (k, c) in &mut self.counts {
            if *k == b {
                match *c {
                    1 => { self.n1 -= 1; self.n2 += 1; }
                    2 => { self.n2 -= 1; self.n3p += 1; }
                    _ => {}
                }
                *c += 1;
                return;
            }
        }
        self.counts.push((b, 1));
        self.n1 += 1;
    }

    #[inline]
    fn get(&self, b: u8) -> u32 {
        for &(k, c) in &self.counts {
            if k == b {
                return c;
            }
        }
        0
    }
}

pub struct KneserNey6 {
    orders: [FastMap<u64, KnNode>; 6],
    d1: [f64; 6],
    d2: [f64; 6],
    d3p: [f64; 6],
}

impl KneserNey6 {
    #[inline(always)]
    fn ctx_key(hist: &[u8; 8], order: usize) -> u64 {
        let mut k = 0u64;
        for i in (8 - order)..8 {
            k = (k << 8) | (hist[i] as u64);
        }
        k
    }

    pub fn train(docs: &[DocText]) -> Self {
        let mut raw_orders: [FastMap<u64, KnNode>; 6] = std::array::from_fn(|_| FastMap::default());
        for doc in docs {
            let mut hist = [0u8; 8];
            for &b in &doc.bytes {
                for ord in 0..6 {
                    let key = Self::ctx_key(&hist, ord);
                    raw_orders[ord].entry(key).or_default().inc(b);
                }
                hist.copy_within(1..8, 0);
                hist[7] = b;
            }
        }
        let mut orders: [FastMap<u64, KnNode>; 6] = std::array::from_fn(|_| FastMap::default());
        for ord in 0..5 {
            let mask = if ord == 0 { 0u64 } else { (1u64 << (8 * ord)) - 1 };
            for (&key_hi, node_hi) in &raw_orders[ord + 1] {
                let key_lo = key_hi & mask;
                let entry = orders[ord].entry(key_lo).or_default();
                for &(b, _) in &node_hi.counts {
                    entry.inc(b);
                }
            }
        }
        orders[5] = std::mem::take(&mut raw_orders[5]);

        let mut d1 = [0.75; 6];
        let mut d2 = [1.0; 6];
        let mut d3p = [1.25; 6];
        for ord in 0..6 {
            let (mut n1, mut n2, mut n3, mut n4) = (0u64, 0u64, 0u64, 0u64);
            for node in orders[ord].values() {
                for &(_, c) in &node.counts {
                    match c {
                        1 => n1 += 1,
                        2 => n2 += 1,
                        3 => n3 += 1,
                        4 => n4 += 1,
                        _ => {}
                    }
                }
            }
            let y = (n1 as f64) / ((n1 + 2 * n2).max(1) as f64);
            if n1 > 0 && n2 > 0 {
                d1[ord] = (1.0 - 2.0 * y * (n2 as f64) / (n1 as f64)).clamp(0.1, 0.99);
            }
            if n2 > 0 && n3 > 0 {
                d2[ord] = (2.0 - 3.0 * y * (n3 as f64) / (n2 as f64)).clamp(0.5, 1.99);
            }
            if n3 > 0 && n4 > 0 {
                d3p[ord] = (3.0 - 4.0 * y * (n4 as f64) / (n3 as f64)).clamp(0.8, 2.99);
            }
        }
        Self { orders, d1, d2, d3p }
    }

    #[inline]
    pub fn prob_byte(&self, hist: &[u8; 8], b: u8) -> f64 {
        let mut p = 1.0 / 256.0;
        for ord in 0..6 {
            let key = Self::ctx_key(hist, ord);
            if let Some(node) = self.orders[ord].get(&key) {
                let c = node.get(b);
                let disc = match c {
                    0 => 0.0,
                    1 => self.d1[ord],
                    2 => self.d2[ord],
                    _ => self.d3p[ord],
                };
                let tot = node.total as f64;
                let lambda = (self.d1[ord] * node.n1 as f64
                    + self.d2[ord] * node.n2 as f64
                    + self.d3p[ord] * node.n3p as f64)
                    / tot;
                p = ((c as f64 - disc).max(0.0) / tot) + lambda * p;
            }
        }
        p.max(1e-12)
    }

    pub fn evaluate_docs(&self, docs: &[DocText]) -> LmEvalMetrics {
        let t0 = std::time::Instant::now();
        let mut total_bits = 0.0f64;
        let mut total_bytes = 0usize;
        let mut doc_bits_bytes: Vec<(f64, usize)> = Vec::with_capacity(docs.len());
        for doc in docs {
            let mut doc_bits = 0.0f64;
            let mut hist = [0u8; 8];
            for &b in &doc.bytes {
                let p = self.prob_byte(&hist, b);
                let loss = -p.log2();
                doc_bits += loss;
                total_bits += loss;
                total_bytes += 1;
                hist.copy_within(1..8, 0);
                hist[7] = b;
            }
            doc_bits_bytes.push((doc_bits, doc.bytes.len()));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let bpb = total_bits / (total_bytes.max(1) as f64);
        LmEvalMetrics {
            bytes: total_bytes,
            bpb,
            bpb_selective_80: bpb,
            bpb_selective_90: bpb,
            high_conf_acc: 0.0,
            elapsed_ms,
            bytes_per_sec: (total_bytes as f64) / (elapsed_ms / 1000.0).max(1e-9),
            doc_bits_bytes,
        }
    }
}

// ============================================================================
// CONTROL 2: Weighted Floating-Point Logistic Bit-Mixer (EXACT same 12 channels!)
// ============================================================================

const MIXER_DIM: usize = 1 + N_CHANNELS_05 * 3; // 37 floats per bit

pub struct WeightedBitMixer {
    pub w: [[f64; MIXER_DIM]; 8],
    pub use_episodic: bool,
}

#[inline(always)]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline(always)]
fn mixer_features(chans: &[(u32, u32, u32, u32); N_CHANNELS_05]) -> [f64; MIXER_DIM] {
    let mut f = [0.0f64; MIXER_DIM];
    f[0] = 1.0;
    for i in 0..N_CHANNELS_05 {
        let (c0, c1, _, _) = chans[i];
        let tot = c0 + c1;
        if tot > 0 {
            let p1 = (c1 as f64 + 0.5) / (tot as f64 + 1.0);
            let logit = (p1 / (1.0 - p1)).ln();
            let lt = (tot as f64 + 1.0).ln();
            f[1 + 3 * i] = logit;
            f[1 + 3 * i + 1] = logit * (lt / (lt + 2.0));
            f[1 + 3 * i + 2] = 1.0;
        }
    }
    f
}

impl WeightedBitMixer {
    pub fn train(mem: &BitMemory05, docs: &[DocText], use_episodic: bool, stride: usize) -> Self {
        let mut w = [[0.0f64; MIXER_DIM]; 8];
        let mut g2 = [[1e-4f64; MIXER_DIM]; 8];
        let mut global_bit_idx = 0usize;
        let lr = 0.12f64;
        let l2 = 1e-5f64;

        for doc in docs {
            let local = BlockLocalCounts::from_doc(doc);
            let mut st = CausalState::new();
            let mut ep = EpisodicBitCache::new(EP05_CAP);
            for &b in &doc.bytes {
                let mut ep_updates = [(0u64, 0u64, 0u8); 8];
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep_updates[k as usize] = (ks[8], ks[9], bit);
                    if global_bit_idx % stride == 0 {
                        let chans = read_channels_lobo(
                            mem,
                            Some(&local),
                            doc.doc_id,
                            &st,
                            &ep,
                            pstate,
                            use_episodic,
                        );
                        let x = mixer_features(&chans);
                        let wk = &mut w[k as usize];
                        let gk = &mut g2[k as usize];
                        let mut z = 0.0f64;
                        for j in 0..MIXER_DIM {
                            z += wk[j] * x[j];
                        }
                        let p = sigmoid(z).clamp(1e-6, 1.0 - 1e-6);
                        let err = p - (bit as f64);
                        for j in 0..MIXER_DIM {
                            let grad = err * x[j] + l2 * wk[j];
                            gk[j] += grad * grad;
                            wk[j] -= (lr / gk[j].sqrt()) * grad;
                        }
                    }
                    global_bit_idx += 1;
                }
                if use_episodic {
                    for &(k3, k5, bit) in &ep_updates {
                        ep.record(k3, k5, bit);
                    }
                }
                st.push_byte(b);
            }
        }
        Self { w, use_episodic }
    }

    pub fn evaluate_docs(&self, mem: &BitMemory05, docs: &[DocText]) -> LmEvalMetrics {
        let t0 = std::time::Instant::now();
        let mut total_bits = 0.0f64;
        let mut total_bytes = 0usize;
        let mut doc_bits_bytes: Vec<(f64, usize)> = Vec::with_capacity(docs.len());
        let mut byte_losses_and_margins: Vec<(f64, f64)> = Vec::new();
        let mut bit_margins_correct: Vec<(f64, u8)> = Vec::new();

        for doc in docs {
            let mut doc_bits = 0.0f64;
            let mut st = CausalState::new();
            let mut ep = EpisodicBitCache::new(EP05_CAP);
            for &b in &doc.bytes {
                let mut byte_loss = 0.0f64;
                let mut byte_margin = 0.0f64;
                let mut ep_updates = [(0u64, 0u64, 0u8); 8];
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep_updates[k as usize] = (ks[8], ks[9], bit);
                    let chans = read_channels_test(mem, &st, &ep, pstate, self.use_episodic);
                    let x = mixer_features(&chans);
                    let wk = &self.w[k as usize];
                    let mut z = 0.0f64;
                    for j in 0..MIXER_DIM {
                        z += wk[j] * x[j];
                    }
                    let p1 = sigmoid(z).clamp(1e-6, 1.0 - 1e-6);
                    let p_true = if bit == 1 { p1 } else { 1.0 - p1 };
                    byte_loss += -p_true.log2();
                    let m = (2.0 * p1 - 1.0).abs();
                    byte_margin += m;
                    let pred = if p1 >= 0.5 { 1u8 } else { 0u8 };
                    bit_margins_correct.push((m, (pred == bit) as u8));
                }
                doc_bits += byte_loss;
                total_bits += byte_loss;
                total_bytes += 1;
                byte_losses_and_margins.push((byte_loss, byte_margin));
                if self.use_episodic {
                    for &(k3, k5, bit) in &ep_updates {
                        ep.record(k3, k5, bit);
                    }
                }
                st.push_byte(b);
            }
            doc_bits_bytes.push((doc_bits, doc.bytes.len()));
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let bpb = total_bits / (total_bytes.max(1) as f64);

        byte_losses_and_margins.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let k80 = ((total_bytes as f64) * 0.80).round().max(1.0) as usize;
        let k90 = ((total_bytes as f64) * 0.90).round().max(1.0) as usize;
        let bpb_sel_80 = byte_losses_and_margins[..k80].iter().map(|x| x.0).sum::<f64>() / (k80 as f64);
        let bpb_sel_90 = byte_losses_and_margins[..k90].iter().map(|x| x.0).sum::<f64>() / (k90 as f64);

        bit_margins_correct.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let kb80 = ((bit_margins_correct.len() as f64) * 0.80).round().max(1.0) as usize;
        let hc_acc = bit_margins_correct[..kb80].iter().map(|x| x.1 as usize).sum::<usize>() as f64
            / (kb80 as f64);

        LmEvalMetrics {
            bytes: total_bytes,
            bpb,
            bpb_selective_80: bpb_sel_80,
            bpb_selective_90: bpb_sel_90,
            high_conf_acc: hc_acc,
            elapsed_ms,
            bytes_per_sec: (total_bytes as f64) / (elapsed_ms / 1000.0).max(1e-9),
            doc_bits_bytes,
        }
    }
}
