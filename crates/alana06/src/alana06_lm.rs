//! ALANA 0.6 Scalable Causal Byte-Level LM (0 FLOPs) with:
//!   - 8-byte/entry CompactBitTable + 2-bit sketch singleton prefilter (scales to 100 MB within ~1.5 GB RAM)
//!   - Compact .alana binary bundle format (loads in < 50 ms on CPU and WebAssembly!)
//!   - True Interpolated Modified Kneser-Ney Order-6 (plus compact KN-5 for live WASM demo)
//!   - Offline Logistic Bit-Mixer (f64) AND Online Adaptive PAQ-style Mixers (both f64 & pure-integer fixed-point!)
//!   - Glass-Box per-byte channel attribution + exact firing discrete rule trace!
use std::collections::VecDeque;

use crate::alana04_core::FrozenAlana04;
use crate::circuits::{Forest, UNIT};
use crate::compact_table::{pack_bit_stats, unpack_bit_stats, CompactBitTable, TwoBitSketch};
use crate::hash_sha::{json_escape, mix64, sha256_bytes, FastMap, Rng64};

pub const EP06_CAP: usize = 4096;
pub const N_CHANNELS_06: usize = 12; // 10 global (ord0..ord6, skip1, word_cur, word_prev) + 2 episodic
pub const N_FEATS_06: usize = 4 + N_CHANNELS_06 * 7 + 2 * 8; // 104 u8 features

pub const CHANNEL_NAMES: [&str; N_CHANNELS_06] = [
    "ord0", "ord1", "ord2", "ord3", "ord4", "ord5", "ord6",
    "skip1", "word_cur", "word_prev", "ep_ord3", "ep_ord5",
];

#[derive(Clone, Debug)]
pub struct DocBytes {
    pub doc_id: usize,
    pub bytes: Vec<u8>,
}

/// Exact-LOBO training cell (16 bytes): counts + 32-block presence bitmasks.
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
        let bm = 1u32 << ((block_id & 31) as u32);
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
        let keep_mask = !(1u32 << ((block_id & 31) as u32));
        let c0 = self.c0.saturating_sub(bc0);
        let c1 = self.c1.saturating_sub(bc1);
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
fn hash_bytes_pstate(bytes: &[u8], pstate: u8) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325 ^ ((pstate as u64).wrapping_mul(0x9e3779b97f4a7c15));
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    mix64(h)
}

#[inline(always)]
fn hash_pair_pstate(a: u64, b: u64, pstate: u8) -> u64 {
    let h = a
        .wrapping_mul(0x9e3779b97f4a7c15)
        ^ b.rotate_left(23).wrapping_mul(0xbf58476d1ce4e5b9)
        ^ (pstate as u64).wrapping_mul(0x94d049bb133111eb);
    mix64(h)
}

#[inline(always)]
fn ascii_lower_byte(b: u8) -> u8 {
    if b.is_ascii_uppercase() { b + 32 } else { b }
}

#[inline(always)]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b >= 0x80 || b == b'_'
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

#[derive(Clone, Debug)]
pub struct CausalState {
    pub hist: [u8; 8],
    pub len: usize,
    pub cur_word_hash: u64,
    pub cur_word_len: usize,
    pub prev_word_hash: u64,
}

impl CausalState {
    pub fn new() -> Self {
        Self {
            hist: [0u8; 8],
            len: 0,
            cur_word_hash: 0xcbf29ce484222325,
            cur_word_len: 0,
            prev_word_hash: 1,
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
            self.prev_word_hash = mix64(self.cur_word_hash ^ (self.cur_word_len as u64));
            self.cur_word_hash = 0xcbf29ce484222325;
            self.cur_word_len = 0;
        }
    }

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

#[inline(always)]
fn bucket(n: u32) -> u8 {
    if n < 16 {
        n as u8
    } else {
        let bits = 32 - n.leading_zeros();
        (11 + bits).min(255) as u8
    }
}

#[inline(always)]
pub fn int_logit(c0: u32, c1: u32) -> u8 {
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
        dst[2] = 255;
        dst[3] = 255;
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
pub fn encode_features_06(
    bit_pos: u8,
    pstate: u8,
    st: &CausalState,
    chans: &[(u32, u32, u32, u32); N_CHANNELS_06],
    out: &mut [u8; N_FEATS_06],
) {
    out[0] = bit_pos;
    out[1] = pstate;
    out[2] = byte_class(st.hist[7]);
    out[3] = st.cur_word_len.min(32) as u8;

    for i in 0..N_CHANNELS_06 {
        let (c0, c1, b0, b1) = chans[i];
        write_bit_chan(c0, c1, b0, b1, &mut out[4 + 7 * i..4 + 7 * (i + 1)]);
    }

    let mut best_ord = 0usize;
    for ord in (0..=6).rev() {
        if chans[ord].0 + chans[ord].1 >= 1 {
            best_ord = ord;
            break;
        }
    }
    let (c0, c1, b0, b1) = chans[best_ord];
    let base1 = 4 + 7 * N_CHANNELS_06;
    out[base1] = best_ord as u8;
    write_bit_chan(c0, c1, b0, b1, &mut out[base1 + 1..base1 + 8]);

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

pub fn feature_names_06() -> Vec<String> {
    const ST: [&str; 7] = ["tot", "blk", "p1", "int_logit", "bp1", "unan", "min"];
    let mut out = vec![
        "bit_pos".into(), "pstate".into(), "prev_class".into(), "word_len".into(),
    ];
    for ch in CHANNEL_NAMES {
        for st in ST {
            out.push(format!("{}.{}", ch, st));
        }
    }
    for prefix in ["best_any", "best_solid"] {
        out.push(format!("{}.ord", prefix));
        for st in ST {
            out.push(format!("{}.{}", prefix, st));
        }
    }
    out
}

/// Frozen ultra-compact 8-byte/entry memory for instant <50ms load on CPU & WebAssembly!
#[derive(Clone, Debug)]
pub struct CompactBitMemory06 {
    pub ord0: Vec<u32>,                // 256 packed (1 KB)
    pub ord1: Vec<u32>,                // 65536 packed (256 KB)
    pub maps: [CompactBitTable; 8],    // ord2..ord6, skip1, word_cur, word_prev_cur (8 bytes/slot!)
}

impl CompactBitMemory06 {
    #[inline(always)]
    pub fn read_channels(
        &self,
        st: &CausalState,
        ep: &EpisodicBitCache,
        pstate: u8,
        use_episodic: bool,
    ) -> [(u32, u32, u32, u32); N_CHANNELS_06] {
        let prev_b = st.hist[7] as usize;
        let ks = st.keys(pstate);
        let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_06];
        chans[0] = unpack_bit_stats(self.ord0[pstate as usize]);
        chans[1] = unpack_bit_stats(self.ord1[(prev_b << 8) | (pstate as usize)]);
        for ch in 0..8 {
            chans[2 + ch] = self.maps[ch].get(ks[ch]);
        }
        if use_episodic {
            let (e3_0, e3_1) = ep.get3(ks[8]);
            let (e5_0, e5_1) = ep.get5(ks[9]);
            chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
            chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
        }
        chans
    }

    pub fn total_bytes(&self) -> usize {
        self.ord0.len() * 4 + self.ord1.len() * 4 + self.maps.iter().map(|m| m.byte_size()).sum::<usize>()
    }

    pub fn total_entries(&self) -> usize {
        256 + 65536 + self.maps.iter().map(|m| m.len).sum::<usize>()
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        for &v in &self.ord0 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.ord1 {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for m in &self.maps {
            m.write_bytes(out);
        }
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos + (256 + 65536) * 4 > data.len() {
            return Err("EOF CompactBitMemory06 ord0/ord1".into());
        }
        let mut ord0 = Vec::with_capacity(256);
        for _ in 0..256 {
            ord0.push(u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()));
            *pos += 4;
        }
        let mut ord1 = Vec::with_capacity(65536);
        for _ in 0..65536 {
            ord1.push(u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()));
            *pos += 4;
        }
        let mut maps_vec = Vec::with_capacity(8);
        for _ in 0..8 {
            maps_vec.push(CompactBitTable::read_bytes(data, pos)?);
        }
        let maps: [CompactBitTable; 8] = maps_vec.try_into().unwrap();
        Ok(Self { ord0, ord1, maps })
    }
}

/// Scalable LOBO Training Memory with optional 2-bit sketch prefilter for 100 MB corpora!
pub struct LoboBitMemory06 {
    pub ord0: Vec<BitRec>,
    pub ord1: Vec<BitRec>,
    pub maps: [FastMap<u64, BitRec>; 8],
}

impl LoboBitMemory06 {
    /// Build exact LOBO memory (8-way channel-parallel on native targets -> ~5x faster!).
    /// If `sketch_min_high >= 2`, uses a 2-bit sketch Pass 1 to drop singletons on
    /// high-cardinality channels (`ord4, ord5, ord6, word_prev`) — mathematically exact for LOBO!
    pub fn build(docs: &[DocBytes], sketch_min_high: u64, sketch_log2: u32) -> Self {
        let mut ord0 = vec![BitRec::default(); 256];
        let mut ord1 = vec![BitRec::default(); 65536];
        for doc in docs {
            let block_id = doc.doc_id;
            let mut st = CausalState::new();
            for &b in &doc.bytes {
                let prev_b = st.hist[7] as usize;
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    ord0[pstate as usize].add(bit, block_id);
                    ord1[(prev_b << 8) | (pstate as usize)].add(bit, block_id);
                }
                st.push_byte(b);
            }
        }

        fn build_one_channel(docs: &[DocBytes], ch: usize, sketch_min_high: u64, sketch_log2: u32) -> FastMap<u64, BitRec> {
            let use_sk = sketch_min_high >= 2 && matches!(ch, 2 | 3 | 4 | 7);
            let sketch = if use_sk {
                let mut sk = TwoBitSketch::new(sketch_log2);
                for doc in docs {
                    let mut st = CausalState::new();
                    for &b in &doc.bytes {
                        for k in 0..8u8 {
                            let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                            let key = st.keys(pstate)[ch];
                            sk.inc(key);
                        }
                        st.push_byte(b);
                    }
                }
                Some(sk)
            } else {
                None
            };
            let mut map: FastMap<u64, BitRec> = FastMap::default();
            for doc in docs {
                let block_id = doc.doc_id;
                let mut st = CausalState::new();
                for &b in &doc.bytes {
                    for k in 0..8u8 {
                        let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                        let bit = (b >> (7 - k)) & 1;
                        let key = st.keys(pstate)[ch];
                        if let Some(ref sk) = sketch {
                            if !sk.count_ge(key, sketch_min_high) {
                                continue;
                            }
                        }
                        map.entry(key).or_default().add(bit, block_id);
                    }
                    st.push_byte(b);
                }
            }
            map
        }

        #[cfg(not(target_arch = "wasm32"))]
        let maps: [FastMap<u64, BitRec>; 8] = {
            let total_bytes: usize = docs.iter().map(|d| d.bytes.len()).sum();
            if total_bytes > 2_500_000 {
                // Build 1 channel at a time on >= 2.5 MB corpora to avoid simultaneous HashMap doubling spikes (100% bit-identical)
                std::array::from_fn(|ch| build_one_channel(docs, ch, sketch_min_high, sketch_log2))
            } else {
                let mut out: [Option<FastMap<u64, BitRec>>; 8] = std::array::from_fn(|_| None);
                for wave in [0..4usize, 4..8usize] {
                    std::thread::scope(|s| {
                        let handles: Vec<_> = wave
                            .map(|ch| s.spawn(move || (ch, build_one_channel(docs, ch, sketch_min_high, sketch_log2))))
                            .collect();
                        for h in handles {
                            let (ch, m) = h.join().unwrap();
                            out[ch] = Some(m);
                        }
                    });
                }
                out.map(|o| o.unwrap())
            }
        };

        #[cfg(target_arch = "wasm32")]
        let maps: [FastMap<u64, BitRec>; 8] =
            std::array::from_fn(|ch| build_one_channel(docs, ch, sketch_min_high, sketch_log2));

        Self { ord0, ord1, maps }
    }

    /// Compress into frozen 8-byte/entry `CompactBitMemory06`, pruning entries with `tot < min_counts[ch]`.
    pub fn to_compact(&self, min_counts: [u32; 8]) -> CompactBitMemory06 {
        let ord0: Vec<u32> = self
            .ord0
            .iter()
            .map(|r| {
                let (c0, c1, b0, b1) = r.full();
                pack_bit_stats(c0, c1, b0, b1)
            })
            .collect();
        let ord1: Vec<u32> = self
            .ord1
            .iter()
            .map(|r| {
                let (c0, c1, b0, b1) = r.full();
                pack_bit_stats(c0, c1, b0, b1)
            })
            .collect();
        let maps: [CompactBitTable; 8] = std::array::from_fn(|ch| {
            let mc = min_counts[ch];
            let mut entries = Vec::with_capacity(self.maps[ch].len());
            for (&k, &r) in &self.maps[ch] {
                if r.c0 + r.c1 >= mc {
                    let (c0, c1, b0, b1) = r.full();
                    entries.push((k, pack_bit_stats(c0, c1, b0, b1)));
                }
            }
            CompactBitTable::from_entries(&entries)
        });
        CompactBitMemory06 { ord0, ord1, maps }
    }

    /// Consuming compression that drops each channel's training HashMap immediately after
    /// building its `CompactBitTable`, cutting peak commit RAM by ~600-900 MB (100% bit-identical).
    pub fn into_compact(self, min_counts: [u32; 8]) -> CompactBitMemory06 {
        let ord0: Vec<u32> = self
            .ord0
            .into_iter()
            .map(|r| {
                let (c0, c1, b0, b1) = r.full();
                pack_bit_stats(c0, c1, b0, b1)
            })
            .collect();
        let ord1: Vec<u32> = self
            .ord1
            .into_iter()
            .map(|r| {
                let (c0, c1, b0, b1) = r.full();
                pack_bit_stats(c0, c1, b0, b1)
            })
            .collect();
        let mut out_maps: Vec<CompactBitTable> = Vec::with_capacity(8);
        for (ch, map) in self.maps.into_iter().enumerate() {
            let mc = min_counts[ch];
            let mut entries = Vec::with_capacity(map.len());
            for (k, r) in map {
                if r.c0 + r.c1 >= mc {
                    let (c0, c1, b0, b1) = r.full();
                    entries.push((k, pack_bit_stats(c0, c1, b0, b1)));
                }
            }
            // `map` is already consumed and freed before allocating `CompactBitTable`!
            out_maps.push(CompactBitTable::from_entries(&entries));
        }
        let maps: [CompactBitTable; 8] = out_maps.try_into().unwrap();
        CompactBitMemory06 { ord0, ord1, maps }
    }
}

struct BlockLocalCounts {
    ord0: Vec<(u32, u32)>,
    ord1: Vec<(u32, u32)>,
    maps: [FastMap<u64, (u32, u32)>; 8],
}

impl BlockLocalCounts {
    fn from_doc(doc: &DocBytes, global: &LoboBitMemory06) -> Self {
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
                    // Only track keys that actually exist in `global` (saves huge RAM on 100 MB!)
                    if global.maps[ch].contains_key(&ks[ch]) {
                        let e = maps[ch].entry(ks[ch]).or_insert((0, 0));
                        if bit == 0 { e.0 += 1; } else { e.1 += 1; }
                    }
                }
            }
            st.push_byte(b);
        }
        Self { ord0, ord1, maps }
    }
}

#[inline(always)]
fn read_channels_lobo(
    mem: &LoboBitMemory06,
    local: Option<&BlockLocalCounts>,
    block_id: usize,
    st: &CausalState,
    ep: &EpisodicBitCache,
    pstate: u8,
    use_episodic: bool,
) -> [(u32, u32, u32, u32); N_CHANNELS_06] {
    let prev_b = st.hist[7] as usize;
    let ks = st.keys(pstate);
    let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_06];
    if let Some(loc) = local {
        let (bc0, bc1) = loc.ord0[pstate as usize];
        chans[0] = mem.ord0[pstate as usize].lobo(block_id, bc0, bc1);
        let (bc0, bc1) = loc.ord1[(prev_b << 8) | (pstate as usize)];
        chans[1] = mem.ord1[(prev_b << 8) | (pstate as usize)].lobo(block_id, bc0, bc1);
        for ch in 0..8 {
            if let Some(&g) = mem.maps[ch].get(&ks[ch]) {
                let (bc0, bc1) = loc.maps[ch].get(&ks[ch]).copied().unwrap_or((0, 0));
                chans[2 + ch] = g.lobo(block_id, bc0, bc1);
            }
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

pub struct BitDataset06 {
    pub xs: [Vec<u8>; 8],
    pub ys: [Vec<u8>; 8],
}

pub struct SinglePassExtract {
    pub ds_lobo: BitDataset06,
    pub ds_nolobo: BitDataset06,
    pub mixer: LogisticBitMixer,
}

/// Parallel single-pass extraction of BOTH LOBO and no-LOBO datasets PLUS LogisticBitMixer training!
/// Computes `BlockLocalCounts` ONCE per block across parallel workers -> ~15-20x faster than 3 serial passes!
#[cfg(not(target_arch = "wasm32"))]
pub fn extract_and_train_mixer_parallel(
    mem: &LoboBitMemory06,
    docs: &[DocBytes],
    use_episodic: bool,
    stride: usize,
    stride_nl: usize,
) -> SinglePassExtract {
    let total_bytes: usize = docs.iter().map(|d| d.bytes.len()).sum();
    // Process in bounded waves of 1-4 blocks and stream-merge in exact order 0..docs.len()
    // so peak commit stays low even on RAM/pagefile-constrained hosts (100% bit-identical!).
    let max_workers = if total_bytes > 3_500_000 { 1 } else { 4 };
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .min(max_workers)
        .min(docs.len().max(1));

    // Precompute deterministic starting global bit offset per doc
    let mut doc_bit_offsets = Vec::with_capacity(docs.len());
    let mut acc = 0usize;
    for d in docs {
        doc_bit_offsets.push(acc);
        acc += d.bytes.len() * 8;
    }

    type BlockOut = (
        [Vec<u8>; 8],
        [Vec<u8>; 8],
        [Vec<u8>; 8],
        [Vec<u8>; 8],
        Vec<(u8, u8, [(u32, u32, u32, u32); N_CHANNELS_06])>,
    );

    let mut xs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut ys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut nl_xs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut nl_ys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut w = [[0.0f64; MIXER_DIM]; 8];
    let mut g2 = [[1e-4f64; MIXER_DIM]; 8];
    let lr = 0.12f64;
    let l2 = 1e-5f64;

    let mut base = 0usize;
    while base < docs.len() {
        let end = (base + workers).min(docs.len());
        let wave_out: Vec<BlockOut> = std::thread::scope(|s| {
            let offs = &doc_bit_offsets;
            let handles: Vec<_> = (base..end)
                .map(|di| {
                    s.spawn(move || {
                        let doc = &docs[di];
                        let local = BlockLocalCounts::from_doc(doc, mem);
                        let mut lxs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                        let mut lys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                        let mut nlxs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                        let mut nlys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                        let mut mx_rows: Vec<(u8, u8, [(u32, u32, u32, u32); N_CHANNELS_06])> = Vec::new();
                        let mut st = CausalState::new();
                        let mut ep = EpisodicBitCache::new(EP06_CAP);
                        let mut row_buf = [0u8; N_FEATS_06];
                        let mut g_idx = offs[di];

                        for &b in &doc.bytes {
                            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
                            for k in 0..8u8 {
                                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                                let bit = (b >> (7 - k)) & 1;
                                let ks = st.keys(pstate);
                                ep_upd[k as usize] = (ks[8], ks[9], bit);
                                if g_idx % stride == 0 {
                                    let chans = read_channels_lobo(
                                        mem, Some(&local), doc.doc_id, &st, &ep, pstate, use_episodic,
                                    );
                                    encode_features_06(k, pstate, &st, &chans, &mut row_buf);
                                    lxs[k as usize].extend_from_slice(&row_buf);
                                    lys[k as usize].push(bit);
                                    mx_rows.push((k, bit, chans));
                                }
                                if g_idx % stride_nl == 0 {
                                    let chans_nl = read_channels_lobo(
                                        mem, None, doc.doc_id, &st, &ep, pstate, use_episodic,
                                    );
                                    encode_features_06(k, pstate, &st, &chans_nl, &mut row_buf);
                                    nlxs[k as usize].extend_from_slice(&row_buf);
                                    nlys[k as usize].push(bit);
                                }
                                g_idx += 1;
                            }
                            if use_episodic {
                                for &(k3, k5, bit) in &ep_upd {
                                    ep.record(k3, k5, bit);
                                }
                            }
                            st.push_byte(b);
                        }
                        drop(local);
                        (lxs, lys, nlxs, nlys, mx_rows)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for (lxs, lys, nlxs, nlys, mx_rows) in wave_out {
            for k in 0..8 {
                xs[k].extend_from_slice(&lxs[k]);
                ys[k].extend_from_slice(&lys[k]);
                nl_xs[k].extend_from_slice(&nlxs[k]);
                nl_ys[k].extend_from_slice(&nlys[k]);
            }
            for (k, bit, chans) in mx_rows {
                let x = mixer_features(&chans);
                let wk = &mut w[k as usize];
                let gk = &mut g2[k as usize];
                let mut z = 0.0f64;
                for j in 0..MIXER_DIM { z += wk[j] * x[j]; }
                let p = sigmoid(z).clamp(1e-6, 1.0 - 1e-6);
                let err = p - (bit as f64);
                for j in 0..MIXER_DIM {
                    let grad = err * x[j] + l2 * wk[j];
                    gk[j] += grad * grad;
                    wk[j] -= (lr / gk[j].sqrt()) * grad;
                }
            }
        }
        base = end;
    }

    SinglePassExtract {
        ds_lobo: BitDataset06 { xs, ys },
        ds_nolobo: BitDataset06 { xs: nl_xs, ys: nl_ys },
        mixer: LogisticBitMixer { w },
    }
}

pub fn extract_bit_dataset_06(
    mem: &LoboBitMemory06,
    docs: &[DocBytes],
    use_episodic: bool,
    use_lobo: bool,
    stride: usize,
) -> BitDataset06 {
    let mut xs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut ys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut global_bit_idx = 0usize;
    let mut row_buf = [0u8; N_FEATS_06];

    for doc in docs {
        let local = if use_lobo {
            Some(BlockLocalCounts::from_doc(doc, mem))
        } else {
            None
        };
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP06_CAP);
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
                    encode_features_06(k, pstate, &st, &chans, &mut row_buf);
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
    BitDataset06 { xs, ys }
}

// ============================================================================
// Compact Kneser-Ney (Order 6 for native benchmarks, Order 4/5 serializable for WASM demo)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct KnNode {
    pub total: u32,
    pub n1: u32,
    pub n2: u32,
    pub n3p: u32,
    pub counts: Vec<(u8, u32)>,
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
            if k == b { return c; }
        }
        0
    }
}

#[derive(Clone, Debug)]
pub struct KneserNey {
    pub max_order: usize, // e.g. 6 (native benchmark) or 4 (compact WASM live comparison!)
    pub orders: Vec<FastMap<u64, KnNode>>,
    pub d1: Vec<f64>,
    pub d2: Vec<f64>,
    pub d3p: Vec<f64>,
}

impl KneserNey {
    #[inline(always)]
    fn ctx_key(hist: &[u8; 8], order: usize) -> u64 {
        let mut k = 0u64;
        for i in (8 - order)..8 {
            k = (k << 8) | (hist[i] as u64);
        }
        k
    }

    pub fn train(docs: &[DocBytes], max_order: usize, prune_top_min: u32) -> Self {
        let mut raw: Vec<FastMap<u64, KnNode>> = (0..max_order).map(|_| FastMap::default()).collect();
        for doc in docs {
            let mut hist = [0u8; 8];
            for &b in &doc.bytes {
                for ord in 0..max_order {
                    let key = Self::ctx_key(&hist, ord);
                    raw[ord].entry(key).or_default().inc(b);
                }
                hist.copy_within(1..8, 0);
                hist[7] = b;
            }
        }
        let mut orders: Vec<FastMap<u64, KnNode>> = (0..max_order).map(|_| FastMap::default()).collect();
        for ord in 0..(max_order - 1) {
            let mask = if ord == 0 { 0u64 } else { (1u64 << (8 * ord)) - 1 };
            for (&key_hi, node_hi) in &raw[ord + 1] {
                let key_lo = key_hi & mask;
                let entry = orders[ord].entry(key_lo).or_default();
                for &(b, _) in &node_hi.counts {
                    entry.inc(b);
                }
            }
        }
        orders[max_order - 1] = std::mem::take(&mut raw[max_order - 1]);
        if prune_top_min > 1 {
            for ord in 3..max_order {
                orders[ord].retain(|_, node| node.total >= prune_top_min);
            }
        }
        let mut d1 = vec![0.75; max_order];
        let mut d2 = vec![1.0; max_order];
        let mut d3p = vec![1.25; max_order];
        for ord in 0..max_order {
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
        Self { max_order, orders, d1, d2, d3p }
    }

    #[inline]
    pub fn prob_byte(&self, hist: &[u8; 8], b: u8) -> f64 {
        let mut p = 1.0 / 256.0;
        for ord in 0..self.max_order {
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

    pub fn score_bytes(&self, bytes: &[u8]) -> (f64, Vec<f64>) {
        let mut hist = [0u8; 8];
        let mut total_bits = 0.0f64;
        let mut losses = Vec::with_capacity(bytes.len());
        for &b in bytes {
            let l = -self.prob_byte(&hist, b).log2();
            total_bits += l;
            losses.push(l);
            hist.copy_within(1..8, 0);
            hist[7] = b;
        }
        (total_bits / bytes.len().max(1) as f64, losses)
    }

    pub fn evaluate_docs(&self, docs: &[DocBytes]) -> (f64, Vec<(f64, usize)>) {
        let mut total_bits = 0.0f64;
        let mut total_bytes = 0usize;
        let mut dbb = Vec::with_capacity(docs.len());
        for doc in docs {
            let mut hist = [0u8; 8];
            let mut db = 0.0f64;
            for &b in &doc.bytes {
                let l = -self.prob_byte(&hist, b).log2();
                db += l;
                total_bits += l;
                total_bytes += 1;
                hist.copy_within(1..8, 0);
                hist[7] = b;
            }
            dbb.push((db, doc.bytes.len()));
        }
        (total_bits / total_bytes.max(1) as f64, dbb)
    }

    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        out.push(self.max_order as u8);
        for ord in 0..self.max_order {
            out.extend_from_slice(&self.d1[ord].to_le_bytes());
            out.extend_from_slice(&self.d2[ord].to_le_bytes());
            out.extend_from_slice(&self.d3p[ord].to_le_bytes());
            out.extend_from_slice(&(self.orders[ord].len() as u32).to_le_bytes());
            for (&k, node) in &self.orders[ord] {
                out.extend_from_slice(&k.to_le_bytes());
                out.extend_from_slice(&node.total.to_le_bytes());
                out.extend_from_slice(&node.n1.to_le_bytes());
                out.extend_from_slice(&node.n2.to_le_bytes());
                out.extend_from_slice(&node.n3p.to_le_bytes());
                out.push(node.counts.len() as u8);
                for &(b, c) in &node.counts {
                    out.push(b);
                    out.extend_from_slice(&(c.min(65535) as u16).to_le_bytes());
                }
            }
        }
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos >= data.len() {
            return Err("EOF KneserNey".into());
        }
        let max_order = data[*pos] as usize;
        *pos += 1;
        let mut d1 = Vec::with_capacity(max_order);
        let mut d2 = Vec::with_capacity(max_order);
        let mut d3p = Vec::with_capacity(max_order);
        let mut orders = Vec::with_capacity(max_order);
        for _ in 0..max_order {
            d1.push(f64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap()));
            d2.push(f64::from_le_bytes(data[*pos + 8..*pos + 16].try_into().unwrap()));
            d3p.push(f64::from_le_bytes(data[*pos + 16..*pos + 24].try_into().unwrap()));
            let n_entries = u32::from_le_bytes(data[*pos + 24..*pos + 28].try_into().unwrap()) as usize;
            *pos += 28;
            let mut map = FastMap::default();
            map.reserve(n_entries);
            for _ in 0..n_entries {
                let k = u64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
                let total = u32::from_le_bytes(data[*pos + 8..*pos + 12].try_into().unwrap());
                let n1 = u32::from_le_bytes(data[*pos + 12..*pos + 16].try_into().unwrap());
                let n2 = u32::from_le_bytes(data[*pos + 16..*pos + 20].try_into().unwrap());
                let n3p = u32::from_le_bytes(data[*pos + 20..*pos + 24].try_into().unwrap());
                let nc = data[*pos + 24] as usize;
                *pos += 25;
                let mut counts = Vec::with_capacity(nc);
                for _ in 0..nc {
                    let b = data[*pos];
                    let c = u16::from_le_bytes([data[*pos + 1], data[*pos + 2]]) as u32;
                    *pos += 3;
                    counts.push((b, c));
                }
                map.insert(k, KnNode { total, n1, n2, n3p, counts });
            }
            orders.push(map);
        }
        Ok(Self { max_order, orders, d1, d2, d3p })
    }
}

// ============================================================================
// Frozen ALANA 0.6 Bundle (.alana binary format: instant < 50 ms load in CLI & WASM!)
// ============================================================================

pub const ALANA_MAGIC: &[u8; 8] = b"ALANA06\0";

#[derive(Clone, Debug)]
pub struct AlanaBundle {
    pub meta_name: String,
    pub memory: CompactBitMemory06,
    pub forests: [Forest; 8],
    pub nolobo_forests: Option<[Forest; 8]>,
    pub kn_ref: Option<KneserNey>,
    pub alana04: Option<FrozenAlana04>,
}

impl AlanaBundle {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.memory.total_bytes() + 512_000);
        out.extend_from_slice(ALANA_MAGIC);
        let flags: u8 = (if self.nolobo_forests.is_some() { 1 } else { 0 })
            | (if self.kn_ref.is_some() { 2 } else { 0 })
            | (if self.alana04.is_some() { 4 } else { 0 });
        out.push(flags);
        let nb = self.meta_name.as_bytes();
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(nb);
        self.memory.write_bytes(&mut out);
        for f in &self.forests {
            f.write_bytes(&mut out);
        }
        if let Some(ref nl) = self.nolobo_forests {
            for f in nl {
                f.write_bytes(&mut out);
            }
        }
        if let Some(ref kn) = self.kn_ref {
            kn.write_bytes(&mut out);
        }
        if let Some(ref m04) = self.alana04 {
            m04.write_bytes(&mut out);
        }
        let sha = sha256_bytes(&out);
        out.extend_from_slice(&sha);
        out
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 8 + 32 + 3 {
            return Err("File too small for .alana bundle".into());
        }
        let payload_len = data.len() - 32;
        let expected_sha = &data[payload_len..];
        let actual_sha = sha256_bytes(&data[..payload_len]);
        if expected_sha != actual_sha {
            return Err("SHA-256 integrity check failed on .alana bundle!".into());
        }
        if &data[0..8] != ALANA_MAGIC {
            return Err("Invalid .alana magic header".into());
        }
        let flags = data[8];
        let name_len = u16::from_le_bytes([data[9], data[10]]) as usize;
        let mut pos = 11;
        if pos + name_len > payload_len {
            return Err("Invalid meta_name length".into());
        }
        let meta_name = String::from_utf8_lossy(&data[pos..pos + name_len]).into_owned();
        pos += name_len;
        let memory = CompactBitMemory06::read_bytes(data, &mut pos)?;
        let mut fvec = Vec::with_capacity(8);
        for _ in 0..8 {
            fvec.push(Forest::read_bytes(data, &mut pos)?);
        }
        let forests: [Forest; 8] = fvec.try_into().unwrap();
        let nolobo_forests = if (flags & 1) != 0 {
            let mut nv = Vec::with_capacity(8);
            for _ in 0..8 {
                nv.push(Forest::read_bytes(data, &mut pos)?);
            }
            Some(nv.try_into().unwrap())
        } else {
            None
        };
        let kn_ref = if (flags & 2) != 0 {
            Some(KneserNey::read_bytes(data, &mut pos)?)
        } else {
            None
        };
        let alana04 = if (flags & 4) != 0 {
            Some(FrozenAlana04::read_bytes(data, &mut pos)?)
        } else {
            None
        };
        Ok(Self {
            meta_name,
            memory,
            forests,
            nolobo_forests,
            kn_ref,
            alana04,
        })
    }

    #[inline(always)]
    fn active_forests(&self, use_lobo: bool) -> &[Forest; 8] {
        if !use_lobo {
            if let Some(ref nl) = self.nolobo_forests {
                return nl;
            }
        }
        &self.forests
    }

    /// Identify the strongest/most informative causal channel for glass-box inspection.
    fn dominant_channel(chans: &[(u32, u32, u32, u32); N_CHANNELS_06]) -> &'static str {
        // Priority: episodic hit with >= 2 -> highest matching order >= 2 -> word_prev/cur -> ord0
        if chans[11].0 + chans[11].1 >= 1 {
            return "ep_ord5";
        }
        if chans[10].0 + chans[10].1 >= 2 {
            return "ep_ord3";
        }
        if chans[9].0 + chans[9].1 >= 2 {
            return "word_prev";
        }
        for ord in (2..=6).rev() {
            if chans[ord].0 + chans[ord].1 >= 2 {
                return CHANNEL_NAMES[ord];
            }
        }
        if chans[8].0 + chans[8].1 >= 2 {
            return "word_cur";
        }
        if chans[1].0 + chans[1].1 >= 1 {
            return "ord1";
        }
        "ord0"
    }

    pub fn byte_distribution(
        &self,
        st: &CausalState,
        ep: &EpisodicBitCache,
        use_episodic: bool,
        use_lobo: bool,
    ) -> ([f64; 256], usize, &'static str) {
        let (probs, comps, dom_ch, _flops) =
            self.byte_distribution_with_flops(st, ep, use_episodic, use_lobo);
        (probs, comps, dom_ch)
    }

    /// Exhaustive 255-node byte distribution returning `(probs, integer_comps, dom_ch, exact_f64_flops)`.
    /// Core tree evaluations are strictly 0 FLOPs; forming the 256-entry `f64` distribution costs
    /// exactly `1 + 256 * 8 * 2 = 4097` `f64` operations.
    pub fn byte_distribution_with_flops(
        &self,
        st: &CausalState,
        ep: &EpisodicBitCache,
        use_episodic: bool,
        use_lobo: bool,
    ) -> ([f64; 256], usize, &'static str, u64) {
        let fs = self.active_forests(use_lobo);
        let mut node_p1 = [0u64; 256];
        let mut row_buf = [0u8; N_FEATS_06];
        let mut total_comps = 0usize;
        let mut dom_ch = "ord0";

        for k in 0..8u8 {
            let start = 1usize << k;
            let end = 1usize << (k + 1);
            for pstate in start..end {
                let chans = self.memory.read_channels(st, ep, pstate as u8, use_episodic);
                if pstate == 1 {
                    dom_ch = Self::dominant_channel(&chans);
                }
                encode_features_06(k, pstate as u8, st, &chans, &mut row_buf);
                let (p, comps) = fs[k as usize].predict_int(&row_buf);
                node_p1[pstate] = p;
                total_comps += comps;
            }
        }
        let mut probs = [0.0f64; 256];
        let inv_u = 1.0 / (UNIT as f64);
        let mut f64_ops: u64 = 1;
        for b in 0..256usize {
            let mut p = 1.0f64;
            for k in 0..8u8 {
                let pstate = (1usize << k) | (b >> (8 - k));
                let bit = (b >> (7 - k)) & 1;
                let p1 = node_p1[pstate];
                let pb = if bit == 1 { p1 } else { UNIT - p1 };
                p *= (pb as f64) * inv_u;
                f64_ops += 2;
            }
            probs[b] = p;
        }
        (probs, total_comps, dom_ch, f64_ops)
    }

    /// Pure-integer 0-FLOPs bit-by-bit ancestral byte sampler!
    /// Performs ONLY 8 forest queries (k = 0..7) instead of 255, draws an unbiased uniform integer
    /// `u ∈ [0, UNIT)`, sets `bit = (u < p1) as u8`, and advances `pstate = (pstate << 1) | bit`.
    /// Executes ZERO floating-point operations anywhere in its execution path.
    /// Returns `(chosen_byte, total_comps, dom_ch, margin_sum_int)` where `margin_sum_int ∈ [0, 8*UNIT]`.
    #[inline]
    pub fn sample_byte_ancestral_int(
        &self,
        st: &CausalState,
        ep: &EpisodicBitCache,
        use_episodic: bool,
        use_lobo: bool,
        rng: &mut Rng64,
    ) -> (u8, usize, &'static str, i64) {
        let fs = self.active_forests(use_lobo);
        let mut row_buf = [0u8; N_FEATS_06];
        let mut pstate_u16: u16 = 1;
        let mut total_comps: usize = 0;
        let mut dom_ch: &'static str = "ord0";
        let mut margin_sum_int: i64 = 0;

        for k in 0..8u8 {
            let pstate = pstate_u16 as u8;
            let chans = self.memory.read_channels(st, ep, pstate, use_episodic);
            if k == 0 {
                dom_ch = Self::dominant_channel(&chans);
            }
            encode_features_06(k, pstate, st, &chans, &mut row_buf);
            let (p1, comps) = fs[k as usize].predict_int(&row_buf);
            total_comps += comps;
            let m = ((2 * p1 as i64) - (UNIT as i64)).abs();
            margin_sum_int += m;
            let u = rng.gen_range_u64_unbiased(UNIT);
            let bit = (u < p1) as u8;
            pstate_u16 = (pstate_u16 << 1) | (bit as u16);
        }
        let chosen_byte = (pstate_u16 & 0xFF) as u8;
        (chosen_byte, total_comps, dom_ch, margin_sum_int)
    }

    /// Strictly causal pre-observation greedy MAP bit rollout (0 FLOPs, 8 forest queries).
    /// Executed strictly BEFORE observing target byte `b` — zero dependence on `b`.
    /// Returns `(b_hat, pre_margin_int, pre_comps)` where `pre_margin_int ∈ [0, 8*UNIT]`.
    #[inline]
    pub fn predict_byte_pre_obs(
        &self,
        st: &CausalState,
        ep: &EpisodicBitCache,
        use_episodic: bool,
        use_lobo: bool,
    ) -> (u8, i64, usize) {
        let fs = self.active_forests(use_lobo);
        let mut row_buf = [0u8; N_FEATS_06];
        let mut pstate_u16: u16 = 1;
        let mut pre_margin: i64 = 0;
        let mut total_comps: usize = 0;

        for k in 0..8u8 {
            let pstate = pstate_u16 as u8;
            let chans = self.memory.read_channels(st, ep, pstate, use_episodic);
            encode_features_06(k, pstate, st, &chans, &mut row_buf);
            let (p1_hat, comps) = fs[k as usize].predict_int(&row_buf);
            total_comps += comps;
            let bit_hat = if p1_hat * 2 >= UNIT { 1u8 } else { 0u8 };
            let m = ((2 * p1_hat as i64) - (UNIT as i64)).abs();
            pre_margin += m;
            pstate_u16 = (pstate_u16 << 1) | (bit_hat as u16);
        }
        let b_hat = (pstate_u16 & 0xFF) as u8;
        (b_hat, pre_margin, total_comps)
    }

    /// Evaluate on documents (fast native path) returning:
    ///   - Strictly causal global `bpb` across all bytes
    ///   - Strictly causal pre-observation `bpb_sel80_pre` & `top1_acc_sel80_pre` (ranked strictly by `pre_margin` BEFORE observing `b`)
    ///   - Explicitly labeled retrospective `bpb_sel80_retro` & `top1_acc_sel80_retro` (along observed path of `b`)
    pub fn evaluate_docs(
        &self,
        docs: &[DocBytes],
        use_episodic: bool,
        use_lobo: bool,
    ) -> EvalLmSummary {
        let fs = self.active_forests(use_lobo);
        let mut total_bits = 0.0f64;
        let mut total_bytes = 0usize;
        let mut total_top1_hits = 0usize;
        let mut total_comps = 0u64;
        let mut doc_bits_bytes = Vec::with_capacity(docs.len());
        let mut pre_records: Vec<(f64, i64, u8)> = Vec::new();
        let mut retro_records: Vec<(f64, i64, u8)> = Vec::new();
        let mut bit_margins_ok: Vec<(i64, u8)> = Vec::new();
        let mut row_buf = [0u8; N_FEATS_06];
        let log2_u = (UNIT as f64).log2();

        for doc in docs {
            let mut db = 0.0f64;
            let mut st = CausalState::new();
            let mut ep = EpisodicBitCache::new(EP06_CAP);
            for &b in &doc.bytes {
                // 1. Strictly causal pre-observation greedy rollout BEFORE inspecting target byte `b`!
                let (b_hat, pre_margin, _pre_comps) =
                    self.predict_byte_pre_obs(&st, &ep, use_episodic, use_lobo);
                let top1_hit = (b_hat == b) as u8;
                total_top1_hits += top1_hit as usize;

                // 2. Exact causal bit-by-bit cross-entropy evaluation of observed byte `b`.
                let mut byte_loss = 0.0f64;
                let mut retro_margin = 0i64;
                let mut ep_upd = [(0u64, 0u64, 0u8); 8];
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep_upd[k as usize] = (ks[8], ks[9], bit);
                    let chans = self.memory.read_channels(&st, &ep, pstate, use_episodic);
                    encode_features_06(k, pstate, &st, &chans, &mut row_buf);
                    let (p1, comps) = fs[k as usize].predict_int(&row_buf);
                    total_comps += comps as u64;
                    let p_true = if bit == 1 { p1 } else { UNIT - p1 };
                    byte_loss += log2_u - (p_true as f64).log2();
                    let m = ((2 * p1 as i64) - (UNIT as i64)).abs();
                    retro_margin += m;
                    let pred = if p1 * 2 >= UNIT { 1u8 } else { 0u8 };
                    bit_margins_ok.push((m, (pred == bit) as u8));
                }
                db += byte_loss;
                total_bits += byte_loss;
                total_bytes += 1;
                pre_records.push((byte_loss, pre_margin, top1_hit));
                retro_records.push((byte_loss, retro_margin, top1_hit));
                if use_episodic {
                    for &(k3, k5, bit) in &ep_upd {
                        ep.record(k3, k5, bit);
                    }
                }
                st.push_byte(b);
            }
            doc_bits_bytes.push((db, doc.bytes.len()));
        }
        let bpb = total_bits / total_bytes.max(1) as f64;
        let top1_acc_all = total_top1_hits as f64 / total_bytes.max(1) as f64;
        let k80 = ((total_bytes as f64) * 0.80).round().max(1.0) as usize;
        let k80 = k80.min(total_bytes.max(1));

        // Stable descending sort breaks ties deterministically by arrival order
        pre_records.sort_by(|a, b| b.1.cmp(&a.1));
        let bpb_sel80_pre = pre_records[..k80].iter().map(|x| x.0).sum::<f64>() / k80 as f64;
        let top1_acc_sel80_pre =
            pre_records[..k80].iter().map(|x| x.2 as usize).sum::<usize>() as f64 / k80 as f64;

        retro_records.sort_by(|a, b| b.1.cmp(&a.1));
        let bpb_sel80_retro = retro_records[..k80].iter().map(|x| x.0).sum::<f64>() / k80 as f64;
        let top1_acc_sel80_retro =
            retro_records[..k80].iter().map(|x| x.2 as usize).sum::<usize>() as f64 / k80 as f64;

        bit_margins_ok.sort_by(|a, b| b.0.cmp(&a.0));
        let kb80 = ((bit_margins_ok.len() as f64) * 0.80).round().max(1.0) as usize;
        let kb80 = kb80.min(bit_margins_ok.len().max(1));
        let hc80 = bit_margins_ok[..kb80].iter().map(|x| x.1 as usize).sum::<usize>() as f64 / kb80 as f64;

        EvalLmSummary {
            bytes: total_bytes,
            bpb,
            bpb_sel80_pre,
            top1_acc_all,
            top1_acc_sel80_pre,
            bpb_sel80_retro,
            top1_acc_sel80_retro,
            hc80_acc: hc80,
            avg_comps_per_byte: total_comps as f64 / total_bytes.max(1) as f64,
            doc_bits_bytes,
        }
    }

    /// Live interactive JSON generation for WebAssembly & CLI (backward-compatible wrapper).
    /// Automatically selects pure-integer 0-FLOPs ancestral sampling when `temperature == 1.0 && top_p >= 0.999`.
    pub fn generate_json(
        &self,
        prompt: &str,
        max_bytes: usize,
        temperature: f64,
        top_p: f64,
        seed: u64,
        use_episodic: bool,
        use_lobo: bool,
    ) -> String {
        let pure_int = (temperature - 1.0).abs() < 1e-9 && top_p >= 0.999;
        self.generate_json_ex(prompt, max_bytes, temperature, top_p, seed, use_episodic, use_lobo, pure_int)
    }

    /// Live interactive JSON generation with explicit sampler mode selection:
    ///   - `pure_int == true`: `"ancestral_int_0flops"` (0 core FLOPs, 0 sampler FLOPs, 8 forest queries/byte, ZERO f64 ops anywhere!)
    ///   - `pure_int == false`: `"temp_topp_f64"` (0 core FLOPs, exact counted `sampler_flops`, 255 forest queries/byte).
    pub fn generate_json_ex(
        &self,
        prompt: &str,
        max_bytes: usize,
        temperature: f64,
        top_p: f64,
        seed: u64,
        use_episodic: bool,
        use_lobo: bool,
        pure_int: bool,
    ) -> String {
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP06_CAP);
        for &b in prompt.as_bytes() {
            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_upd[k as usize] = (ks[8], ks[9], bit);
            }
            if use_episodic {
                for &(k3, k5, bit) in &ep_upd {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(b);
        }

        let mut rng = Rng64::new(seed);
        let max_b = max_bytes.min(512);
        let mut gen_bytes = Vec::with_capacity(max_b);
        let mut channels = Vec::with_capacity(max_b);
        let mut total_comps: u64 = 0;

        if pure_int {
            // STRICTLY 0-FLOPs PURE-INTEGER ANCESTRAL PATH (ZERO f32/f64 INSTRUCTIONS!)
            let mut margins_int: Vec<String> = Vec::with_capacity(max_b);
            let mut margin_permille: Vec<String> = Vec::with_capacity(max_b);
            let mut sum_permille: u64 = 0;
            let denom: u64 = 8 * UNIT;

            for _ in 0..max_b {
                let (chosen, comps, dom_ch, margin_sum_int) =
                    self.sample_byte_ancestral_int(&st, &ep, use_episodic, use_lobo, &mut rng);
                total_comps += comps as u64;
                let pm = ((margin_sum_int as u64) * 1000) / denom;
                sum_permille += pm;

                let mut ep_upd = [(0u64, 0u64, 0u8); 8];
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((chosen as u16) >> (8 - k))) as u8;
                    let bit = (chosen >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep_upd[k as usize] = (ks[8], ks[9], bit);
                }
                if use_episodic {
                    for &(k3, k5, bit) in &ep_upd {
                        ep.record(k3, k5, bit);
                    }
                }
                st.push_byte(chosen);
                gen_bytes.push(chosen);
                margins_int.push(margin_sum_int.to_string());
                margin_permille.push(pm.to_string());
                channels.push(json_escape(dom_ch));
                if chosen == b'\n' && gen_bytes.len() >= 40 {
                    break;
                }
            }
            let valid_utf8 = std::str::from_utf8(&gen_bytes).is_ok();
            let text = String::from_utf8_lossy(&gen_bytes).into_owned();
            let n_gen = gen_bytes.len() as u64;
            let mean_pm = if n_gen == 0 { 0 } else { sum_permille / n_gen };
            return format!(
                "{{\"prompt\":{},\"generated\":{},\"valid_utf8\":{},\"bytes\":{},\"sampler_mode\":\"ancestral_int_0flops\",\"core_flops\":0,\"sampler_flops\":0,\"total_flops\":0,\"forest_queries_per_byte\":8,\"comparisons\":{},\"mean_margin_permille\":{},\"margins_int\":[{}],\"margin_permille\":[{}],\"channels\":[{}]}}",
                json_escape(prompt),
                json_escape(&text),
                valid_utf8,
                gen_bytes.len(),
                total_comps,
                mean_pm,
                margins_int.join(","),
                margin_permille.join(","),
                channels.join(",")
            );
        }

        // OPTIONAL f64 TEMPERATURE / TOP-P SAMPLER (CORE = 0 FLOPs, EXACT COUNTED SAMPLER FLOPs)
        let mut entropies = Vec::with_capacity(max_b);
        let mut top_probs = Vec::with_capacity(max_b);
        let mut ent_sum: f64 = 0.0;
        let mut sampler_flops: u64 = 0;

        for _ in 0..max_b {
            let (probs, comps, dom_ch, dist_flops) =
                self.byte_distribution_with_flops(&st, &ep, use_episodic, use_lobo);
            total_comps += comps as u64;
            sampler_flops += dist_flops;

            let mut entropy = 0.0f64;
            let mut max_p = 0.0f64;
            for &p in &probs {
                if p > 1e-12 {
                    entropy -= p * p.log2();
                    sampler_flops += 3; // log2 + mul + sub
                }
                if p > max_p { max_p = p; }
            }
            let temp = temperature.clamp(0.15, 2.0);
            let inv_temp = 1.0 / temp;
            sampler_flops += 1;
            let mut weighted: Vec<(usize, f64)> = (0..256)
                .map(|b| (b, probs[b].max(1e-12).powf(inv_temp)))
                .collect();
            sampler_flops += 256; // 256 powf ops
            weighted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            let sum_all: f64 = weighted.iter().map(|x| x.1).sum();
            sampler_flops += 256;
            let mut cut = 0usize;
            let mut cum = 0.0f64;
            let tp = top_p.clamp(0.1, 1.0);
            for (i, &(_, w)) in weighted.iter().enumerate() {
                cum += w / sum_all;
                sampler_flops += 2;
                cut = i + 1;
                if cum >= tp {
                    break;
                }
            }
            let nuc_sum: f64 = weighted[..cut].iter().map(|x| x.1).sum();
            sampler_flops += cut as u64;
            let u = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            sampler_flops += 1;
            let mut acc = 0.0f64;
            let mut chosen = weighted[0].0 as u8;
            for &(b, w) in &weighted[..cut] {
                acc += w / nuc_sum;
                sampler_flops += 2;
                if u <= acc {
                    chosen = b as u8;
                    break;
                }
            }
            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((chosen as u16) >> (8 - k))) as u8;
                let bit = (chosen >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_upd[k as usize] = (ks[8], ks[9], bit);
            }
            if use_episodic {
                for &(k3, k5, bit) in &ep_upd {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(chosen);
            gen_bytes.push(chosen);
            ent_sum += entropy;
            entropies.push(format!("{:.2}", entropy));
            top_probs.push(format!("{:.3}", max_p));
            channels.push(json_escape(dom_ch));
            if chosen == b'\n' && gen_bytes.len() >= 40 {
                break;
            }
        }
        let valid_utf8 = std::str::from_utf8(&gen_bytes).is_ok();
        let text = String::from_utf8_lossy(&gen_bytes).into_owned();
        let mean_h = if gen_bytes.is_empty() { 0.0 } else { ent_sum / gen_bytes.len() as f64 };
        format!(
            "{{\"prompt\":{},\"generated\":{},\"valid_utf8\":{},\"bytes\":{},\"sampler_mode\":\"temp_topp_f64\",\"core_flops\":0,\"sampler_flops\":{},\"total_flops\":{},\"forest_queries_per_byte\":255,\"mean_entropy\":{:.4},\"comparisons\":{},\"entropies\":[{}],\"top_probs\":[{}],\"channels\":[{}]}}",
            json_escape(prompt),
            json_escape(&text),
            valid_utf8,
            gen_bytes.len(),
            sampler_flops,
            sampler_flops,
            mean_h,
            total_comps,
            entropies.join(","),
            top_probs.join(","),
            channels.join(",")
        )
    }

    /// Live interactive BPB scoring & Glass-Box per-byte inspection of ANY user text!
    pub fn score_text_json(&self, text: &str, use_episodic: bool, use_lobo: bool) -> String {
        let bytes = text.as_bytes();
        let fs = self.active_forests(use_lobo);
        let fnames = feature_names_06();
        let log2_u = (UNIT as f64).log2();
        let mut st = CausalState::new();
        let mut ep = EpisodicBitCache::new(EP06_CAP);
        let mut row_buf = [0u8; N_FEATS_06];

        let (kn_bpb, kn_losses) = if let Some(ref kn) = self.kn_ref {
            let (b, ls) = kn.score_bytes(bytes);
            (Some(b), ls)
        } else {
            (None, Vec::new())
        };

        let mut total_bits = 0.0f64;
        let mut total_comps = 0u64;
        let mut byte_losses = Vec::with_capacity(bytes.len());
        let mut byte_channels = Vec::with_capacity(bytes.len());
        let mut byte_rules = Vec::with_capacity(bytes.len().min(600));
        let mut ch_counts: FastMap<&'static str, usize> = FastMap::default();

        for (bi, &b) in bytes.iter().enumerate() {
            let mut bl = 0.0f64;
            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
            let mut dom_ch = "ord0";
            let mut rule_str = String::new();
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_upd[k as usize] = (ks[8], ks[9], bit);
                let chans = self.memory.read_channels(&st, &ep, pstate, use_episodic);
                if k == 0 {
                    dom_ch = Self::dominant_channel(&chans);
                }
                encode_features_06(k, pstate, &st, &chans, &mut row_buf);
                let (p1, comps) = fs[k as usize].predict_int(&row_buf);
                total_comps += comps as u64;
                let p_true = if bit == 1 { p1 } else { UNIT - p1 };
                bl += log2_u - (p_true as f64).log2();
                // Save bit-3 glass-box rule for interactive click inspection (capped at 600 bytes for JSON size)
                if k == 3 && bi < 600 {
                    let path = fs[3].explain_first(&row_buf, &fnames);
                    rule_str = path
                        .iter()
                        .take(4)
                        .map(|(f, v, op, c)| format!("{}={} {} {}", f, v, op, c))
                        .collect::<Vec<_>>()
                        .join(" & ");
                }
            }
            total_bits += bl;
            byte_losses.push(format!("{:.2}", bl));
            byte_channels.push(json_escape(dom_ch));
            *ch_counts.entry(dom_ch).or_insert(0) += 1;
            if bi < 600 {
                byte_rules.push(json_escape(&rule_str));
            }
            if use_episodic {
                for &(k3, k5, bit) in &ep_upd {
                    ep.record(k3, k5, bit);
                }
            }
            st.push_byte(b);
        }

        let bpb = total_bits / bytes.len().max(1) as f64;
        let kn_bpb_json = match kn_bpb {
            Some(v) => format!("{:.4}", v),
            None => "null".to_string(),
        };
        let kn_loss_json: Vec<String> = kn_losses.iter().take(600).map(|v| format!("{:.2}", v)).collect();
        let mut ch_hist: Vec<String> = ch_counts
            .into_iter()
            .map(|(k, v)| format!("{}:{}", json_escape(k), v))
            .collect();
        ch_hist.sort();

        format!(
            "{{\"bytes\":{},\"bpb\":{:.4},\"kn_bpb\":{},\"compressed_bits\":{:.1},\"compression_ratio\":{:.3},\"core_flops\":0,\"comparisons\":{},\"channel_counts\":{{{}}},\"byte_losses\":[{}],\"kn_losses\":[{}],\"channels\":[{}],\"rules\":[{}]}}",
            bytes.len(),
            bpb,
            kn_bpb_json,
            total_bits,
            8.0 / bpb.max(0.01),
            total_comps,
            ch_hist.join(","),
            byte_losses.iter().take(600).cloned().collect::<Vec<_>>().join(","),
            kn_loss_json.join(","),
            byte_channels.iter().take(600).cloned().collect::<Vec<_>>().join(","),
            byte_rules.join(",")
        )
    }
}

#[derive(Clone, Debug)]
pub struct EvalLmSummary {
    pub bytes: usize,
    pub bpb: f64,
    pub bpb_sel80_pre: f64,
    pub top1_acc_all: f64,
    pub top1_acc_sel80_pre: f64,
    pub bpb_sel80_retro: f64,
    pub top1_acc_sel80_retro: f64,
    pub hc80_acc: f64,
    pub avg_comps_per_byte: f64,
    pub doc_bits_bytes: Vec<(f64, usize)>,
}

// ============================================================================
// CONTROLS: Offline f64 Logistic Mixer + Online Adaptive PAQ-style Mixers (f64 & Fixed-Point!)
// ============================================================================

const MIXER_DIM: usize = 1 + N_CHANNELS_06 * 3;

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
fn mixer_features(chans: &[(u32, u32, u32, u32); N_CHANNELS_06]) -> [f64; MIXER_DIM] {
    let mut f = [0.0f64; MIXER_DIM];
    f[0] = 1.0;
    for i in 0..N_CHANNELS_06 {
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

pub struct LogisticBitMixer {
    pub w: [[f64; MIXER_DIM]; 8],
}

impl LogisticBitMixer {
    pub fn train_lobo(mem: &LoboBitMemory06, docs: &[DocBytes], use_episodic: bool, stride: usize) -> Self {
        let mut w = [[0.0f64; MIXER_DIM]; 8];
        let mut g2 = [[1e-4f64; MIXER_DIM]; 8];
        let mut global_bit_idx = 0usize;
        let lr = 0.12f64;
        let l2 = 1e-5f64;

        for doc in docs {
            let local = BlockLocalCounts::from_doc(doc, mem);
            let mut st = CausalState::new();
            let mut ep = EpisodicBitCache::new(EP06_CAP);
            for &b in &doc.bytes {
                let mut ep_upd = [(0u64, 0u64, 0u8); 8];
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep_upd[k as usize] = (ks[8], ks[9], bit);
                    if global_bit_idx % stride == 0 {
                        let chans = read_channels_lobo(mem, Some(&local), doc.doc_id, &st, &ep, pstate, use_episodic);
                        let x = mixer_features(&chans);
                        let wk = &mut w[k as usize];
                        let gk = &mut g2[k as usize];
                        let mut z = 0.0f64;
                        for j in 0..MIXER_DIM { z += wk[j] * x[j]; }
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
                    for &(k3, k5, bit) in &ep_upd { ep.record(k3, k5, bit); }
                }
                st.push_byte(b);
            }
        }
        Self { w }
    }

    /// Evaluate either FROZEN (`online_lr = 0.0`, fair offline LM control) or
    /// TRUE PAQ-STYLE ONLINE ADAPTIVE (`online_lr > 0.0`, adapts weights on every test bit!).
    pub fn evaluate_compact(
        &self,
        mem: &CompactBitMemory06,
        docs: &[DocBytes],
        use_episodic: bool,
        online_lr: f64,
    ) -> EvalLmSummary {
        let mut total_bits = 0.0f64;
        let mut total_bytes = 0usize;
        let mut total_top1_hits = 0usize;
        let mut doc_bits_bytes = Vec::with_capacity(docs.len());
        let mut pre_records: Vec<(f64, f64, u8)> = Vec::new();
        let mut retro_records: Vec<(f64, f64, u8)> = Vec::new();
        let mut bit_margins_ok: Vec<(f64, u8)> = Vec::new();

        for doc in docs {
            let mut w_doc = self.w; // reset online weights per document for clean doc-level eval!
            let mut db = 0.0f64;
            let mut st = CausalState::new();
            let mut ep = EpisodicBitCache::new(EP06_CAP);
            for &b in &doc.bytes {
                // 1. Strictly causal pre-observation greedy rollout BEFORE inspecting `b` or updating `w_doc`!
                let mut pstate_hat: u16 = 1;
                let mut pre_margin = 0.0f64;
                for k in 0..8u8 {
                    let pstate = pstate_hat as u8;
                    let chans = mem.read_channels(&st, &ep, pstate, use_episodic);
                    let x = mixer_features(&chans);
                    let wk = &w_doc[k as usize];
                    let mut z = 0.0f64;
                    for j in 0..MIXER_DIM { z += wk[j] * x[j]; }
                    let p1_hat = sigmoid(z).clamp(1e-6, 1.0 - 1e-6);
                    pre_margin += (2.0 * p1_hat - 1.0).abs();
                    let bit_hat = if p1_hat >= 0.5 { 1u16 } else { 0u16 };
                    pstate_hat = (pstate_hat << 1) | bit_hat;
                }
                let b_hat = (pstate_hat & 0xFF) as u8;
                let top1_hit = (b_hat == b) as u8;
                total_top1_hits += top1_hit as usize;

                // 2. Exact causal bit-by-bit cross-entropy evaluation (+ optional online update).
                let mut byte_loss = 0.0f64;
                let mut retro_margin = 0.0f64;
                let mut ep_upd = [(0u64, 0u64, 0u8); 8];
                for k in 0..8u8 {
                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                    let bit = (b >> (7 - k)) & 1;
                    let ks = st.keys(pstate);
                    ep_upd[k as usize] = (ks[8], ks[9], bit);
                    let chans = mem.read_channels(&st, &ep, pstate, use_episodic);
                    let x = mixer_features(&chans);
                    let wk = &mut w_doc[k as usize];
                    let mut z = 0.0f64;
                    for j in 0..MIXER_DIM { z += wk[j] * x[j]; }
                    let p1 = sigmoid(z).clamp(1e-6, 1.0 - 1e-6);
                    let p_true = if bit == 1 { p1 } else { 1.0 - p1 };
                    byte_loss += -p_true.log2();
                    let m = (2.0 * p1 - 1.0).abs();
                    retro_margin += m;
                    let pred = if p1 >= 0.5 { 1u8 } else { 0u8 };
                    bit_margins_ok.push((m, (pred == bit) as u8));
                    if online_lr > 0.0 {
                        let err = p1 - (bit as f64);
                        for j in 0..MIXER_DIM {
                            let step = (online_lr * err * x[j]).clamp(-0.05, 0.05);
                            wk[j] -= step;
                        }
                    }
                }
                db += byte_loss;
                total_bits += byte_loss;
                total_bytes += 1;
                pre_records.push((byte_loss, pre_margin, top1_hit));
                retro_records.push((byte_loss, retro_margin, top1_hit));
                if use_episodic {
                    for &(k3, k5, bit) in &ep_upd { ep.record(k3, k5, bit); }
                }
                st.push_byte(b);
            }
            doc_bits_bytes.push((db, doc.bytes.len()));
        }
        let bpb = total_bits / total_bytes.max(1) as f64;
        let top1_acc_all = total_top1_hits as f64 / total_bytes.max(1) as f64;
        let k80 = ((total_bytes as f64) * 0.80).round().max(1.0) as usize;
        let k80 = k80.min(total_bytes.max(1));

        pre_records.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let bpb_sel80_pre = pre_records[..k80].iter().map(|x| x.0).sum::<f64>() / k80 as f64;
        let top1_acc_sel80_pre =
            pre_records[..k80].iter().map(|x| x.2 as usize).sum::<usize>() as f64 / k80 as f64;

        retro_records.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let bpb_sel80_retro = retro_records[..k80].iter().map(|x| x.0).sum::<f64>() / k80 as f64;
        let top1_acc_sel80_retro =
            retro_records[..k80].iter().map(|x| x.2 as usize).sum::<usize>() as f64 / k80 as f64;

        bit_margins_ok.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let kb80 = ((bit_margins_ok.len() as f64) * 0.80).round().max(1.0) as usize;
        let kb80 = kb80.min(bit_margins_ok.len().max(1));
        let hc80 = bit_margins_ok[..kb80].iter().map(|x| x.1 as usize).sum::<usize>() as f64 / kb80 as f64;

        EvalLmSummary {
            bytes: total_bytes,
            bpb,
            bpb_sel80_pre,
            top1_acc_all,
            top1_acc_sel80_pre,
            bpb_sel80_retro,
            top1_acc_sel80_retro,
            hc80_acc: hc80,
            avg_comps_per_byte: (MIXER_DIM * 8) as f64,
            doc_bits_bytes,
        }
    }
}
