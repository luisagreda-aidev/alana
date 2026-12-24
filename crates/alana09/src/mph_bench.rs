//! Module 6 — ALANA 0.9b Locked Compression Benchmark (`resultados/v09/bench_mph_compression.json`):
//! Compares on identical corpora, identical LOBO training data, and identical 48x12 Classic forests (`0 FLOPs`):
//!   1. `v0.6.1 Open-Addr 8B/slot` (`CompactBitTable`, ~13.8-19.1 B/entry)
//!   2. `ALANA 0.9 MPH-4B` (Split-Bucket Displacement MPH, 100% occupancy, ~4.58 B/entry)
//!   3. `ALANA 0.9 MPH-4B + Stolcke Info-Gain Pruning` (pure-integer KL-proxy pruning, 0 FLOPs)
//!   4. `ALANA 0.9 ShardedColdStore` (hot `ord0..ord4 + skip1 + word_cur + forests` in RAM,
//!      cold `ord5, ord6, word_prev` read on-demand from 4 KB aligned shards via bounded LRU cache)
//!
//! Benchmarks:
//!   - Spanish: `es_gsd_train.txt` -> `es_ancora_test.txt` & `es_coser_test.txt`
//!   - English WikiText-2: `wikitext2_train.txt` (10.8 MB) -> `wikitext2_test.txt` (1.26 MB)
//!   - English text8 100 MB: `text8_train.txt` (90 MB) -> `text8_test.txt` (5 MB), `--sketch 3 --prune 3`

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::circuits::{paired_doc_bpb_bootstrap, train_classic_forest_parallel, Forest, UNIT};
use crate::hash_sha::{json_escape, mix64, sha256_file, FastMap};
use crate::mph_table::{
    bucket, int_logit, pack_bit_stats_v06, prune_by_info_gain, unpack_bit_stats_v06,
    CompactBitTable, CountCodec, MphBitTable, ShardedColdStore, TwoBitSketch,
};

pub const EP09_CAP: usize = 4096;
pub const N_CHANNELS_09: usize = 12;
pub const N_FEATS_09: usize = 4 + N_CHANNELS_09 * 7 + 2 * 8; // 104 u8 features

/// Locked codec and Stolcke Info-Gain Pruning parameters (calibrated strictly on es_gsd internal dev!).
pub const LOCKED_CODEC: CountCodec = CountCodec::LogLut6;
pub const LOCKED_IG_THRESH: u64 = 16;
pub const LOCKED_IG_MAX_DELTA: u8 = 4;

#[derive(Clone, Debug)]
pub struct DocBytes {
    pub doc_id: usize,
    pub bytes: Vec<u8>,
}

fn split_into_blocks(raw: &[u8], n_blocks: usize) -> Vec<DocBytes> {
    let nb = n_blocks.max(1).min(32);
    if raw.is_empty() {
        return Vec::new();
    }
    let chunk = (raw.len() + nb - 1) / nb;
    let mut docs = Vec::with_capacity(nb);
    let mut start = 0usize;
    for b_id in 0..nb {
        if start >= raw.len() { break; }
        let mut end = if b_id + 1 == nb { raw.len() } else { (start + chunk).min(raw.len()) };
        if end < raw.len() {
            if let Some(rel) = raw[end..].iter().position(|&c| c == b'\n') {
                if rel < 4096 { end += rel + 1; }
            }
        }
        docs.push(DocBytes { doc_id: b_id, bytes: raw[start..end].to_vec() });
        start = end;
    }
    docs
}

fn split_eval_docs(raw: &[u8], target_docs: usize) -> Vec<DocBytes> {
    if let Ok(s) = std::str::from_utf8(raw) {
        if s.contains("\n===DOC===\n") {
            let mut docs = Vec::new();
            for (i, part) in s.split("\n===DOC===\n").enumerate() {
                if !part.is_empty() {
                    docs.push(DocBytes { doc_id: i, bytes: part.as_bytes().to_vec() });
                }
            }
            if docs.len() >= 3 {
                return docs;
            }
        }
    }
    let nb = target_docs.max(1).min((raw.len() / 512).max(1));
    let chunk = (raw.len() + nb - 1) / nb;
    let mut docs = Vec::with_capacity(nb);
    let mut start = 0usize;
    for i in 0..nb {
        if start >= raw.len() { break; }
        let mut end = if i + 1 == nb { raw.len() } else { (start + chunk).min(raw.len()) };
        if end < raw.len() {
            if let Some(rel) = raw[end..].iter().position(|&c| c == b'\n') {
                if rel < 2048 { end += rel + 1; }
            }
        }
        docs.push(DocBytes { doc_id: i, bytes: raw[start..end].to_vec() });
        start = end;
    }
    docs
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

#[inline(always)]
fn hash_pair_pstate(a: u64, b: u64, pstate: u8) -> u64 {
    let h = a
        .wrapping_mul(0x9e3779b97f4a7c15)
        ^ b.rotate_left(23).wrapping_mul(0xbf58476d1ce4e5b9)
        ^ (pstate as u64).wrapping_mul(0x94d049bb133111eb);
    mix64(h)
}

#[derive(Clone, Debug)]
struct CausalState09 {
    hist: [u8; 8],
    cur_word_hash: u64,
    cur_word_len: usize,
    prev_word_hash: u64,
}

impl CausalState09 {
    fn new() -> Self {
        Self {
            hist: [0u8; 8],
            cur_word_hash: 0xcbf29ce484222325,
            cur_word_len: 0,
            prev_word_hash: 1,
        }
    }

    #[inline(always)]
    fn push_byte(&mut self, b: u8) {
        self.hist.copy_within(1..8, 0);
        self.hist[7] = b;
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

    /// Exact hierarchical keys:
    ///   ord2 (24b), ord3 (32b), ord4 (40b), ord5 (48b), ord6 (56b exact!),
    ///   skip1 (24b), word_cur (64b), word_prev (64b), ep3 (=ord3), ep5 (=ord5).
    /// Note: `ord4 & 0xFFFF_FFFF == ord3`, `ord5 & 0xFF_FFFF_FFFF == ord4`,
    /// `ord6 & 0xFFFF_FFFF_FFFF == ord5` -> exact zero-overhead parent backoff for IG pruning!
    #[inline(always)]
    fn keys(&self, pstate: u8) -> [u64; 10] {
        let ord2 = ((self.hist[6] as u64) << 16) | ((self.hist[7] as u64) << 8) | (pstate as u64);
        let ord3 = ((self.hist[5] as u64) << 24) | ord2;
        let ord4 = ((self.hist[4] as u64) << 32) | ord3;
        let ord5 = ((self.hist[3] as u64) << 40) | ord4;
        let ord6 = ((self.hist[2] as u64) << 48) | ord5;
        let skip1 = ((self.hist[5] as u64) << 16) | ((self.hist[6] as u64) << 8) | (pstate as u64);
        let w_cur = hash_pair_pstate(self.cur_word_hash, self.cur_word_len as u64, pstate);
        let w_prev = hash_pair_pstate(self.prev_word_hash, self.cur_word_hash, pstate);
        [ord2, ord3, ord4, ord5, ord6, skip1, w_cur, w_prev, ord3, ord5]
    }
}

#[derive(Clone, Debug)]
struct EpisodicBitCache {
    cap: usize,
    m3: FastMap<u64, (u32, u32)>,
    q3: VecDeque<u64>,
    m5: FastMap<u64, (u32, u32)>,
    q5: VecDeque<u64>,
}

impl EpisodicBitCache {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            m3: FastMap::default(),
            q3: VecDeque::with_capacity(cap.min(512) + 1),
            m5: FastMap::default(),
            q5: VecDeque::with_capacity(cap.min(512) + 1),
        }
    }

    #[inline(always)]
    fn get3(&self, k: u64) -> (u32, u32) {
        self.m3.get(&k).copied().unwrap_or((0, 0))
    }

    #[inline(always)]
    fn get5(&self, k: u64) -> (u32, u32) {
        self.m5.get(&k).copied().unwrap_or((0, 0))
    }

    #[inline(always)]
    fn record(&mut self, k3: u64, k5: u64, bit: u8) {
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
fn encode_features_09(
    bit_pos: u8,
    pstate: u8,
    st: &CausalState09,
    chans: &[(u32, u32, u32, u32); N_CHANNELS_09],
    out: &mut [u8; N_FEATS_09],
) {
    out[0] = bit_pos;
    out[1] = pstate;
    out[2] = byte_class(st.hist[7]);
    out[3] = st.cur_word_len.min(32) as u8;

    for i in 0..N_CHANNELS_09 {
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
    let base1 = 4 + 7 * N_CHANNELS_09;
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

#[derive(Clone, Copy, Debug, Default)]
struct BitRec {
    c0: u32,
    c1: u32,
    mask0: u32,
    mask1: u32,
}

impl BitRec {
    #[inline(always)]
    fn add(&mut self, bit: u8, block_id: usize) {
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
    fn lobo(self, block_id: usize, bc0: u32, bc1: u32) -> (u32, u32, u32, u32) {
        let keep_mask = !(1u32 << ((block_id & 31) as u32));
        let c0 = self.c0.saturating_sub(bc0);
        let c1 = self.c1.saturating_sub(bc1);
        let b0 = (self.mask0 & keep_mask).count_ones();
        let b1 = (self.mask1 & keep_mask).count_ones();
        (c0, c1, b0, b1)
    }

    #[inline(always)]
    fn full(self) -> (u32, u32, u32, u32) {
        (self.c0, self.c1, self.mask0.count_ones(), self.mask1.count_ones())
    }
}

struct LoboBitMemory09 {
    ord0: Vec<BitRec>,
    ord1: Vec<BitRec>,
    maps: [FastMap<u64, BitRec>; 8],
    word_prev_parent: FastMap<u64, u64>,
}

impl LoboBitMemory09 {
    fn build(docs: &[DocBytes], sketch_min_high: u64, sketch_log2: u32) -> Self {
        let mut ord0 = vec![BitRec::default(); 256];
        let mut ord1 = vec![BitRec::default(); 65536];
        for doc in docs {
            let block_id = doc.doc_id;
            let mut st = CausalState09::new();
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

        fn build_one_channel(
            docs: &[DocBytes],
            ch: usize,
            sketch_min_high: u64,
            sketch_log2: u32,
        ) -> (FastMap<u64, BitRec>, Option<FastMap<u64, u64>>) {
            let use_sk = sketch_min_high >= 2 && matches!(ch, 2 | 3 | 4 | 7);
            let sketch = if use_sk {
                let mut sk = TwoBitSketch::new(sketch_log2);
                for doc in docs {
                    let mut st = CausalState09::new();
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
            let mut parent_map: Option<FastMap<u64, u64>> = if ch == 7 {
                Some(FastMap::default())
            } else {
                None
            };
            for doc in docs {
                let block_id = doc.doc_id;
                let mut st = CausalState09::new();
                for &b in &doc.bytes {
                    for k in 0..8u8 {
                        let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                        let bit = (b >> (7 - k)) & 1;
                        let ks = st.keys(pstate);
                        let key = ks[ch];
                        if let Some(ref sk) = sketch {
                            if !sk.count_ge(key, sketch_min_high) {
                                continue;
                            }
                        }
                        map.entry(key).or_default().add(bit, block_id);
                        if let Some(ref mut pm) = parent_map {
                            pm.entry(key).or_insert(ks[6]); // word_cur parent of word_prev
                        }
                    }
                    st.push_byte(b);
                }
            }
            (map, parent_map)
        }

        let total_bytes: usize = docs.iter().map(|d| d.bytes.len()).sum();
        let mut word_prev_parent = FastMap::default();
        let maps: [FastMap<u64, BitRec>; 8] = if total_bytes > 2_500_000 {
            let mut vec_m: Vec<FastMap<u64, BitRec>> = Vec::with_capacity(8);
            for ch in 0..8 {
                let (m, pm) = build_one_channel(docs, ch, sketch_min_high, sketch_log2);
                if let Some(p) = pm {
                    word_prev_parent = p;
                }
                vec_m.push(m);
            }
            vec_m.try_into().unwrap()
        } else {
            let mut out: [Option<FastMap<u64, BitRec>>; 8] = std::array::from_fn(|_| None);
            let mut wp: Option<FastMap<u64, u64>> = None;
            for wave in [0..4usize, 4..8usize] {
                std::thread::scope(|s| {
                    let handles: Vec<_> = wave
                        .map(|ch| {
                            s.spawn(move || {
                                let (m, pm) = build_one_channel(docs, ch, sketch_min_high, sketch_log2);
                                (ch, m, pm)
                            })
                        })
                        .collect();
                    for h in handles {
                        let (ch, m, pm) = h.join().unwrap();
                        out[ch] = Some(m);
                        if let Some(p) = pm {
                            wp = Some(p);
                        }
                    }
                });
            }
            if let Some(p) = wp {
                word_prev_parent = p;
            }
            out.map(|o| o.unwrap())
        };

        Self {
            ord0,
            ord1,
            maps,
            word_prev_parent,
        }
    }

    fn extract_lobo_dataset(
        &self,
        docs: &[DocBytes],
        stride: usize,
        ig_mask: Option<(u64, u8)>,
    ) -> ([Vec<u8>; 8], [Vec<u8>; 8]) {
        let total_bytes: usize = docs.iter().map(|d| d.bytes.len()).sum();
        let max_workers = if total_bytes > 3_500_000 { 1 } else { 4 };
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .min(max_workers)
            .min(docs.len().max(1));

        let mut doc_bit_offsets = Vec::with_capacity(docs.len());
        let mut acc = 0usize;
        for d in docs {
            doc_bit_offsets.push(acc);
            acc += d.bytes.len() * 8;
        }

        let mut xs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
        let mut ys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());

        let mut base = 0usize;
        while base < docs.len() {
            let end = (base + workers).min(docs.len());
            let wave_out: Vec<([Vec<u8>; 8], [Vec<u8>; 8])> = std::thread::scope(|s| {
                let offs = &doc_bit_offsets;
                let handles: Vec<_> = (base..end)
                    .map(|di| {
                        s.spawn(move || {
                            let doc = &docs[di];
                            // Local counts for exact LOBO subtraction
                            let mut loc0 = vec![(0u32, 0u32); 256];
                            let mut loc1 = vec![(0u32, 0u32); 65536];
                            let mut locm: [FastMap<u64, (u32, u32)>; 8] =
                                std::array::from_fn(|_| FastMap::default());
                            let mut st = CausalState09::new();
                            for &b in &doc.bytes {
                                let prev_b = st.hist[7] as usize;
                                for k in 0..8u8 {
                                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                                    let bit = (b >> (7 - k)) & 1;
                                    if bit == 0 {
                                        loc0[pstate as usize].0 += 1;
                                        loc1[(prev_b << 8) | (pstate as usize)].0 += 1;
                                    } else {
                                        loc0[pstate as usize].1 += 1;
                                        loc1[(prev_b << 8) | (pstate as usize)].1 += 1;
                                    }
                                    let ks = st.keys(pstate);
                                    for ch in 0..8 {
                                        if self.maps[ch].contains_key(&ks[ch]) {
                                            let e = locm[ch].entry(ks[ch]).or_insert((0, 0));
                                            if bit == 0 { e.0 += 1; } else { e.1 += 1; }
                                        }
                                    }
                                }
                                st.push_byte(b);
                            }

                            let mut lxs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                            let mut lys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                            let mut st2 = CausalState09::new();
                            let mut ep = EpisodicBitCache::new(EP09_CAP);
                            let mut row_buf = [0u8; N_FEATS_09];
                            let mut g_idx = offs[di];

                            for &b in &doc.bytes {
                                let prev_b = st2.hist[7] as usize;
                                let mut ep_upd = [(0u64, 0u64, 0u8); 8];
                                for k in 0..8u8 {
                                    let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                                    let bit = (b >> (7 - k)) & 1;
                                    let ks = st2.keys(pstate);
                                    ep_upd[k as usize] = (ks[8], ks[9], bit);
                                    if g_idx % stride == 0 {
                                        let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_09];
                                        let (bc0, bc1) = loc0[pstate as usize];
                                        chans[0] = self.ord0[pstate as usize].lobo(doc.doc_id, bc0, bc1);
                                        let (bc0, bc1) = loc1[(prev_b << 8) | (pstate as usize)];
                                        chans[1] = self.ord1[(prev_b << 8) | (pstate as usize)]
                                            .lobo(doc.doc_id, bc0, bc1);
                                        for ch in 0..8 {
                                            if let Some(&g) = self.maps[ch].get(&ks[ch]) {
                                                let (lc0, lc1) =
                                                    locm[ch].get(&ks[ch]).copied().unwrap_or((0, 0));
                                                chans[2 + ch] = g.lobo(doc.doc_id, lc0, lc1);
                                            }
                                        }
                                        // Optional IG-pruning-consistent LOBO masking (strictly training-only!)
                                        if let Some((ig_t, ig_d)) = ig_mask {
                                            // ord4 (chans[4]) vs ord3 (chans[3])
                                            if crate::mph_table::should_prune_info_gain(
                                                chans[4].0, chans[4].1, chans[3].0, chans[3].1, ig_t, ig_d,
                                            ) {
                                                chans[4] = (0, 0, 0, 0);
                                            }
                                            // ord5 (chans[5]) vs surviving ord4 -> ord3
                                            let p5 = if chans[4].0 + chans[4].1 > 0 { chans[4] } else { chans[3] };
                                            if crate::mph_table::should_prune_info_gain(
                                                chans[5].0, chans[5].1, p5.0, p5.1, ig_t, ig_d,
                                            ) {
                                                chans[5] = (0, 0, 0, 0);
                                            }
                                            // ord6 (chans[6]) vs surviving ord5 -> ord4 -> ord3
                                            let p6 = if chans[5].0 + chans[5].1 > 0 {
                                                chans[5]
                                            } else if chans[4].0 + chans[4].1 > 0 {
                                                chans[4]
                                            } else {
                                                chans[3]
                                            };
                                            if crate::mph_table::should_prune_info_gain(
                                                chans[6].0, chans[6].1, p6.0, p6.1, ig_t, ig_d,
                                            ) {
                                                chans[6] = (0, 0, 0, 0);
                                            }
                                            // word_prev (chans[9]) vs word_cur (chans[8])
                                            if crate::mph_table::should_prune_info_gain(
                                                chans[9].0, chans[9].1, chans[8].0, chans[8].1, ig_t, ig_d,
                                            ) {
                                                chans[9] = (0, 0, 0, 0);
                                            }
                                        }
                                        let (e3_0, e3_1) = ep.get3(ks[8]);
                                        let (e5_0, e5_1) = ep.get5(ks[9]);
                                        chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
                                        chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
                                        encode_features_09(k, pstate, &st2, &chans, &mut row_buf);
                                        lxs[k as usize].extend_from_slice(&row_buf);
                                        lys[k as usize].push(bit);
                                    }
                                    g_idx += 1;
                                }
                                for &(k3, k5, bit) in &ep_upd {
                                    ep.record(k3, k5, bit);
                                }
                                st2.push_byte(b);
                            }
                            (lxs, lys)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            for (lxs, lys) in wave_out {
                for k in 0..8 {
                    xs[k].extend_from_slice(&lxs[k]);
                    ys[k].extend_from_slice(&lys[k]);
                }
            }
            base = end;
        }
        (xs, ys)
    }

    /// Consume training HashMaps one channel at a time into flat vectors (`~560 MB` even on text8!),
    /// immediately freeing ~2.2 GB of HashMap overhead!
    fn into_flat(self, min_counts: [u32; 8]) -> FlatChannelData {
        let ord0: Vec<u32> = self
            .ord0
            .into_iter()
            .map(|r| {
                let (c0, c1, b0, b1) = r.full();
                pack_bit_stats_v06(c0, c1, b0, b1)
            })
            .collect();
        let ord1: Vec<u32> = self
            .ord1
            .into_iter()
            .map(|r| {
                let (c0, c1, b0, b1) = r.full();
                pack_bit_stats_v06(c0, c1, b0, b1)
            })
            .collect();
        let wp_map = self.word_prev_parent;
        let mut word_prev_parents = Vec::new();
        let mut channels_vec: Vec<Vec<(u64, u32)>> = Vec::with_capacity(8);
        for (ch, map) in self.maps.into_iter().enumerate() {
            let mc = min_counts[ch];
            let mut entries = Vec::with_capacity(map.len());
            if ch == 7 {
                word_prev_parents.reserve(map.len());
            }
            for (k, r) in map {
                if r.c0 + r.c1 >= mc {
                    let (c0, c1, b0, b1) = r.full();
                    entries.push((k, pack_bit_stats_v06(c0, c1, b0, b1)));
                    if ch == 7 {
                        word_prev_parents.push(wp_map.get(&k).copied().unwrap_or(0));
                    }
                }
            }
            entries.shrink_to_fit();
            channels_vec.push(entries);
        }
        drop(wp_map);
        let channels: [Vec<(u64, u32)>; 8] = channels_vec.try_into().unwrap();
        FlatChannelData {
            ord0,
            ord1,
            channels,
            word_prev_parents,
        }
    }
}

struct FlatChannelData {
    ord0: Vec<u32>,
    ord1: Vec<u32>,
    channels: [Vec<(u64, u32)>; 8],
    word_prev_parents: Vec<u64>,
}

// ---------------------------------------------------------------------------
// Unified Frozen Memory Trait + 3 Implementations (OpenAddr8B, Mph4B, ShardedCold)
// ---------------------------------------------------------------------------

trait BitChannelReader {
    fn read_channels(
        &mut self,
        st: &CausalState09,
        ep: &EpisodicBitCache,
        pstate: u8,
    ) -> [(u32, u32, u32, u32); N_CHANNELS_09];
}

struct OpenAddrMemory {
    ord0: Vec<u32>,
    ord1: Vec<u32>,
    maps: [CompactBitTable; 8],
}

impl OpenAddrMemory {
    fn from_flat(flat: &FlatChannelData) -> Self {
        let maps: [CompactBitTable; 8] =
            std::array::from_fn(|ch| CompactBitTable::from_entries(&flat.channels[ch]));
        Self {
            ord0: flat.ord0.clone(),
            ord1: flat.ord1.clone(),
            maps,
        }
    }

    fn total_bytes(&self) -> usize {
        self.ord0.len() * 4
            + self.ord1.len() * 4
            + self.maps.iter().map(|m| m.byte_size()).sum::<usize>()
    }

    fn total_entries(&self) -> usize {
        256 + 65536 + self.maps.iter().map(|m| m.len).sum::<usize>()
    }
}

impl BitChannelReader for OpenAddrMemory {
    #[inline(always)]
    fn read_channels(
        &mut self,
        st: &CausalState09,
        ep: &EpisodicBitCache,
        pstate: u8,
    ) -> [(u32, u32, u32, u32); N_CHANNELS_09] {
        let prev_b = st.hist[7] as usize;
        let ks = st.keys(pstate);
        let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_09];
        chans[0] = unpack_bit_stats_v06(self.ord0[pstate as usize]);
        chans[1] = unpack_bit_stats_v06(self.ord1[(prev_b << 8) | (pstate as usize)]);
        for ch in 0..8 {
            chans[2 + ch] = self.maps[ch].get(ks[ch]);
        }
        let (e3_0, e3_1) = ep.get3(ks[8]);
        let (e5_0, e5_1) = ep.get5(ks[9]);
        chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
        chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
        chans
    }
}

struct MphMemory09 {
    ord0: Vec<u32>,
    ord1: Vec<u32>,
    maps: [MphBitTable; 8],
    pruned_entries: usize,
}

impl MphMemory09 {
    fn from_flat_unpruned(flat: &FlatChannelData, codec: CountCodec) -> Self {
        let maps: [MphBitTable; 8] =
            std::array::from_fn(|ch| MphBitTable::from_v06_entries(&flat.channels[ch], codec));
        Self {
            ord0: flat.ord0.clone(),
            ord1: flat.ord1.clone(),
            maps,
            pruned_entries: 0,
        }
    }

    /// Build `MphMemory09` with top-down-consistent Stolcke Information-Gain Pruning on
    /// high-order channels (`ord4`, `ord5`, `ord6`, `word_prev`), comparing each child against
    /// its ACTUAL surviving backoff ancestor!
    fn from_flat_ig_pruned(
        flat: &FlatChannelData,
        codec: CountCodec,
        ig_thresh: u64,
        max_delta: u8,
    ) -> Self {
        let m_ord2 = MphBitTable::from_v06_entries(&flat.channels[0], codec);
        let m_ord3 = MphBitTable::from_v06_entries(&flat.channels[1], codec);
        let m_skip1 = MphBitTable::from_v06_entries(&flat.channels[5], codec);
        let m_wcur = MphBitTable::from_v06_entries(&flat.channels[6], codec);

        let mut pruned_total = 0usize;

        // ord4 (ch=2) backed off to surviving ord3 (k & 0xFFFF_FFFF)
        let (kept_ord4, p4) = prune_by_info_gain(
            &flat.channels[2],
            |_, k| {
                let (c0, c1, _, _) = m_ord3.get(k & 0xFFFF_FFFF);
                (c0, c1)
            },
            ig_thresh,
            max_delta,
        );
        pruned_total += p4;
        let m_ord4 = MphBitTable::from_v06_entries(&kept_ord4, codec);
        drop(kept_ord4);

        // ord5 (ch=3) backed off to surviving ord4 (falling back to ord3 if ord4 was pruned!)
        let (kept_ord5, p5) = prune_by_info_gain(
            &flat.channels[3],
            |_, k| {
                let (c0, c1, _, _) = m_ord4.get(k & 0xFF_FFFF_FFFF);
                if c0 + c1 > 0 {
                    (c0, c1)
                } else {
                    let (a0, a1, _, _) = m_ord3.get(k & 0xFFFF_FFFF);
                    (a0, a1)
                }
            },
            ig_thresh,
            max_delta,
        );
        pruned_total += p5;
        let m_ord5 = MphBitTable::from_v06_entries(&kept_ord5, codec);
        drop(kept_ord5);

        // ord6 (ch=4) backed off to surviving ord5 -> ord4 -> ord3
        let (kept_ord6, p6) = prune_by_info_gain(
            &flat.channels[4],
            |_, k| {
                let (c0, c1, _, _) = m_ord5.get(k & 0xFFFF_FFFF_FFFF);
                if c0 + c1 > 0 {
                    (c0, c1)
                } else {
                    let (b0, b1, _, _) = m_ord4.get(k & 0xFF_FFFF_FFFF);
                    if b0 + b1 > 0 {
                        (b0, b1)
                    } else {
                        let (a0, a1, _, _) = m_ord3.get(k & 0xFFFF_FFFF);
                        (a0, a1)
                    }
                }
            },
            ig_thresh,
            max_delta,
        );
        pruned_total += p6;
        let m_ord6 = MphBitTable::from_v06_entries(&kept_ord6, codec);
        drop(kept_ord6);

        // word_prev (ch=7) backed off to surviving word_cur
        let (kept_wp, p7) = prune_by_info_gain(
            &flat.channels[7],
            |idx, _| {
                let pk = flat.word_prev_parents[idx];
                let (c0, c1, _, _) = m_wcur.get(pk);
                (c0, c1)
            },
            ig_thresh,
            max_delta,
        );
        pruned_total += p7;
        let m_wprev = MphBitTable::from_v06_entries(&kept_wp, codec);
        drop(kept_wp);

        Self {
            ord0: flat.ord0.clone(),
            ord1: flat.ord1.clone(),
            maps: [m_ord2, m_ord3, m_ord4, m_ord5, m_ord6, m_skip1, m_wcur, m_wprev],
            pruned_entries: pruned_total,
        }
    }

    fn total_bytes(&self) -> usize {
        self.ord0.len() * 4
            + self.ord1.len() * 4
            + self.maps.iter().map(|m| m.byte_size()).sum::<usize>()
    }

    fn total_entries(&self) -> usize {
        256 + 65536 + self.maps.iter().map(|m| m.len).sum::<usize>()
    }

    fn hot_only_bytes(&self) -> usize {
        // Hot channels in RAM: ord0, ord1, ord2(0), ord3(1), ord4(2), skip1(5), word_cur(6)
        self.ord0.len() * 4
            + self.ord1.len() * 4
            + self.maps[0].byte_size()
            + self.maps[1].byte_size()
            + self.maps[2].byte_size()
            + self.maps[5].byte_size()
            + self.maps[6].byte_size()
    }

    fn mean_occupancy(&self) -> f64 {
        let sum_len: usize = self.maps.iter().map(|m| m.len).sum();
        let sum_slots: usize = self.maps.iter().map(|m| m.slots.len()).sum();
        if sum_slots == 0 { 1.0 } else { sum_len as f64 / sum_slots as f64 }
    }

    fn mean_overflow_pct(&self) -> f64 {
        let sum_len: usize = self.maps.iter().map(|m| m.len).sum();
        let sum_ovf: usize = self.maps.iter().map(|m| m.overflow.len()).sum();
        if sum_len == 0 { 0.0 } else { sum_ovf as f64 / sum_len as f64 * 100.0 }
    }
}

impl BitChannelReader for MphMemory09 {
    #[inline(always)]
    fn read_channels(
        &mut self,
        st: &CausalState09,
        ep: &EpisodicBitCache,
        pstate: u8,
    ) -> [(u32, u32, u32, u32); N_CHANNELS_09] {
        let prev_b = st.hist[7] as usize;
        let ks = st.keys(pstate);
        let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_09];
        chans[0] = unpack_bit_stats_v06(self.ord0[pstate as usize]);
        chans[1] = unpack_bit_stats_v06(self.ord1[(prev_b << 8) | (pstate as usize)]);
        for ch in 0..8 {
            chans[2 + ch] = self.maps[ch].get(ks[ch]);
        }
        let (e3_0, e3_1) = ep.get3(ks[8]);
        let (e5_0, e5_1) = ep.get5(ks[9]);
        chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
        chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
        chans
    }
}

/// Hybrid Hot-RAM (`ord0..ord4 + skip1 + word_cur`) + Cold-Disk (`ord5, ord6, word_prev`) reader.
struct ShardedHybridMemory<'a> {
    hot: &'a MphMemory09,
    cold: ShardedColdStore,
}

impl<'a> BitChannelReader for ShardedHybridMemory<'a> {
    #[inline(always)]
    fn read_channels(
        &mut self,
        st: &CausalState09,
        ep: &EpisodicBitCache,
        pstate: u8,
    ) -> [(u32, u32, u32, u32); N_CHANNELS_09] {
        let prev_b = st.hist[7] as usize;
        let ks = st.keys(pstate);
        let mut chans = [(0u32, 0u32, 0u32, 0u32); N_CHANNELS_09];
        chans[0] = unpack_bit_stats_v06(self.hot.ord0[pstate as usize]);
        chans[1] = unpack_bit_stats_v06(self.hot.ord1[(prev_b << 8) | (pstate as usize)]);
        // Hot maps in RAM: ord2(0), ord3(1), ord4(2), skip1(5), word_cur(6)
        chans[2] = self.hot.maps[0].get(ks[0]);
        chans[3] = self.hot.maps[1].get(ks[1]);
        chans[4] = self.hot.maps[2].get(ks[2]);
        chans[7] = self.hot.maps[5].get(ks[5]);
        chans[8] = self.hot.maps[6].get(ks[6]);
        // Cold maps via ShardedColdStore (ord5=0, ord6=1, word_prev=2)
        chans[5] = self.cold.get(0, ks[3]);
        chans[6] = self.cold.get(1, ks[4]);
        chans[9] = self.cold.get(2, ks[7]);
        let (e3_0, e3_1) = ep.get3(ks[8]);
        let (e5_0, e5_1) = ep.get5(ks[9]);
        chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
        chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
        chans
    }
}

#[derive(Clone, Debug)]
struct LmEvalMetrics {
    bytes: usize,
    bpb: f64,
    bpb_sel80_pre: f64,
    top1_acc_all: f64,
    top1_acc_sel80_pre: f64,
    hc80_acc: f64,
    us_per_byte: f64,
    bps: f64,
    avg_comps_per_byte: f64,
    doc_bits_bytes: Vec<(f64, usize)>,
}

fn evaluate_reader<R: BitChannelReader>(
    reader: &mut R,
    forests: &[Forest; 8],
    docs: &[DocBytes],
) -> LmEvalMetrics {
    let t0 = Instant::now();
    let mut total_bits = 0.0f64;
    let mut total_bytes = 0usize;
    let mut total_top1_hits = 0usize;
    let mut total_comps = 0u64;
    let mut doc_bits_bytes = Vec::with_capacity(docs.len());
    let mut pre_records: Vec<(f64, i64, u8)> = Vec::new();
    let mut bit_margins_ok: Vec<(i64, u8)> = Vec::new();
    let mut row_buf = [0u8; N_FEATS_09];
    let log2_u = (UNIT as f64).log2();

    for doc in docs {
        let mut db = 0.0f64;
        let mut st = CausalState09::new();
        let mut ep = EpisodicBitCache::new(EP09_CAP);
        for &b in &doc.bytes {
            // 1. Strictly causal pre-observation greedy rollout BEFORE observing target byte `b`!
            let mut pstate_u16: u16 = 1;
            let mut pre_margin: i64 = 0;
            for k in 0..8u8 {
                let pstate = pstate_u16 as u8;
                let chans = reader.read_channels(&st, &ep, pstate);
                encode_features_09(k, pstate, &st, &chans, &mut row_buf);
                let (p1_hat, _) = forests[k as usize].predict_int(&row_buf);
                let bit_hat = if p1_hat * 2 >= UNIT { 1u8 } else { 0u8 };
                pre_margin += ((2 * p1_hat as i64) - (UNIT as i64)).abs();
                pstate_u16 = (pstate_u16 << 1) | (bit_hat as u16);
            }
            let b_hat = (pstate_u16 & 0xFF) as u8;
            let top1_hit = (b_hat == b) as u8;
            total_top1_hits += top1_hit as usize;

            // 2. Exact causal bit-by-bit cross-entropy evaluation of observed byte `b`.
            let mut byte_loss = 0.0f64;
            let mut ep_upd = [(0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let ks = st.keys(pstate);
                ep_upd[k as usize] = (ks[8], ks[9], bit);
                let chans = reader.read_channels(&st, &ep, pstate);
                encode_features_09(k, pstate, &st, &chans, &mut row_buf);
                let (p1, comps) = forests[k as usize].predict_int(&row_buf);
                total_comps += comps as u64;
                let p_true = if bit == 1 { p1 } else { UNIT - p1 };
                byte_loss += log2_u - (p_true as f64).log2();
                let m = ((2 * p1 as i64) - (UNIT as i64)).abs();
                let pred = if p1 * 2 >= UNIT { 1u8 } else { 0u8 };
                bit_margins_ok.push((m, (pred == bit) as u8));
            }
            db += byte_loss;
            total_bits += byte_loss;
            total_bytes += 1;
            pre_records.push((byte_loss, pre_margin, top1_hit));
            for &(k3, k5, bit) in &ep_upd {
                ep.record(k3, k5, bit);
            }
            st.push_byte(b);
        }
        doc_bits_bytes.push((db, doc.bytes.len()));
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-9);
    let bps = total_bytes as f64 / elapsed;
    let us_per_byte = 1e6 / bps.max(1.0);
    let bpb = total_bits / total_bytes.max(1) as f64;
    let top1_acc_all = total_top1_hits as f64 / total_bytes.max(1) as f64;

    let k80 = ((total_bytes as f64) * 0.80).round().max(1.0) as usize;
    let k80 = k80.min(total_bytes.max(1));
    pre_records.sort_by(|a, b| b.1.cmp(&a.1));
    let bpb_sel80_pre = pre_records[..k80].iter().map(|x| x.0).sum::<f64>() / k80 as f64;
    let top1_acc_sel80_pre =
        pre_records[..k80].iter().map(|x| x.2 as usize).sum::<usize>() as f64 / k80 as f64;

    bit_margins_ok.sort_by(|a, b| b.0.cmp(&a.0));
    let kb80 = ((bit_margins_ok.len() as f64) * 0.80).round().max(1.0) as usize;
    let kb80 = kb80.min(bit_margins_ok.len().max(1));
    let hc80_acc =
        bit_margins_ok[..kb80].iter().map(|x| x.1 as usize).sum::<usize>() as f64 / kb80 as f64;

    LmEvalMetrics {
        bytes: total_bytes,
        bpb,
        bpb_sel80_pre,
        top1_acc_all,
        top1_acc_sel80_pre,
        hc80_acc,
        us_per_byte,
        bps,
        avg_comps_per_byte: total_comps as f64 / total_bytes.max(1) as f64,
        doc_bits_bytes,
    }
}

/// Dev-only calibration strictly inside `es_gsd_train.txt` (90% train / 10% dev split — NEVER touches held-out test!).
pub fn run_mph_dev_diagnostic(root: &Path) -> Result<(), String> {
    let raw = fs::read(root.join("datos_v06").join("es_gsd_train.txt"))
        .map_err(|e| format!("Read es_gsd_train: {}", e))?;
    let cut = (raw.len() * 9) / 10;
    let tr_docs = split_into_blocks(&raw[..cut], 20);
    let dev_docs = split_eval_docs(&raw[cut..], 40);
    println!(
        "=== ALANA 0.9b MPH-4B DEV CALIBRATION (es_gsd internal 90/10 split: tr={} B, dev={} B) ===",
        cut,
        raw.len() - cut
    );

    let mem = LoboBitMemory09::build(&tr_docs, 1, 25);
    let (xs, ys) = mem.extract_lobo_dataset(&tr_docs, 9, None);
    let forests: [Forest; 8] = std::array::from_fn(|k| {
        train_classic_forest_parallel(
            &xs[k], &ys[k], ys[k].len(), N_FEATS_09, 1, 32, 11, 14, 24, 1729 + (k as u64) * 1000,
        )
    });
    drop((xs, ys));

    // Also test IG-consistent LOBO forests for T=16, max_delta=4 and T=24, max_delta=6!
    let (xs_ig16, ys_ig16) = mem.extract_lobo_dataset(&tr_docs, 9, Some((16, 4)));
    let forests_ig16: [Forest; 8] = std::array::from_fn(|k| {
        train_classic_forest_parallel(
            &xs_ig16[k], &ys_ig16[k], ys_ig16[k].len(), N_FEATS_09, 1, 32, 11, 14, 24, 1729 + (k as u64) * 1000,
        )
    });
    drop((xs_ig16, ys_ig16));

    let (xs_ig32, ys_ig32) = mem.extract_lobo_dataset(&tr_docs, 9, Some((32, 8)));
    let forests_ig32: [Forest; 8] = std::array::from_fn(|k| {
        train_classic_forest_parallel(
            &xs_ig32[k], &ys_ig32[k], ys_ig32[k].len(), N_FEATS_09, 1, 32, 11, 14, 24, 1729 + (k as u64) * 1000,
        )
    });
    drop((xs_ig32, ys_ig32));

    let flat = mem.into_flat([1, 1, 2, 2, 2, 1, 1, 2]);

    let mut open = OpenAddrMemory::from_flat(&flat);
    let ev_open = evaluate_reader(&mut open, &forests, &dev_docs);
    println!(
        "  [Open-Addr 8B]              entries={:8} | mem={:6.2} MB ({:5.2} B/e) | BPB={:.5} | sel80={:.5}",
        open.total_entries(), open.total_bytes() as f64 / 1048576.0,
        open.total_bytes() as f64 / open.total_entries() as f64,
        ev_open.bpb, ev_open.bpb_sel80_pre
    );
    drop(open);

    let mut mph = MphMemory09::from_flat_unpruned(&flat, CountCodec::LogLut6);
    let ev_m = evaluate_reader(&mut mph, &forests, &dev_docs);
    println!(
        "  [MPH-4B LogLut6]            entries={:8} | mem={:6.2} MB ({:5.2} B/e) | BPB={:.5} (Δ={:+.5})",
        mph.total_entries(), mph.total_bytes() as f64 / 1048576.0,
        mph.total_bytes() as f64 / mph.total_entries() as f64,
        ev_m.bpb, ev_m.bpb - ev_open.bpb
    );
    drop(mph);

    // Test 1: Same frozen forests with tight IG thresholds
    for &(thresh, md) in &[(4u64, 2u8), (8, 3), (12, 4), (16, 4)] {
        let mut mph_ig = MphMemory09::from_flat_ig_pruned(&flat, CountCodec::LogLut6, thresh, md);
        let ev_ig = evaluate_reader(&mut mph_ig, &forests, &dev_docs);
        println!(
            "  [Frozen-Forest IG T={:2} d={}] entries={:8} (pruned={:7}) | mem={:6.2} MB | BPB={:.5} (Δ={:+.5})",
            thresh, md, mph_ig.total_entries(), mph_ig.pruned_entries,
            mph_ig.total_bytes() as f64 / 1048576.0, ev_ig.bpb, ev_ig.bpb - ev_open.bpb
        );
    }

    // Test 2: IG-consistent LOBO forests (zero train/test mismatch!)
    {
        let mut mph_ig16 = MphMemory09::from_flat_ig_pruned(&flat, CountCodec::LogLut6, 16, 4);
        let ev_ig16 = evaluate_reader(&mut mph_ig16, &forests_ig16, &dev_docs);
        println!(
            "  [IG-Matched-LOBO T=16 d=4]  entries={:8} (pruned={:7}) | mem={:6.2} MB | BPB={:.5} (Δ={:+.5})",
            mph_ig16.total_entries(), mph_ig16.pruned_entries,
            mph_ig16.total_bytes() as f64 / 1048576.0, ev_ig16.bpb, ev_ig16.bpb - ev_open.bpb
        );
    }
    {
        let mut mph_ig32 = MphMemory09::from_flat_ig_pruned(&flat, CountCodec::LogLut6, 32, 8);
        let ev_ig32 = evaluate_reader(&mut mph_ig32, &forests_ig32, &dev_docs);
        println!(
            "  [IG-Matched-LOBO T=32 d=8]  entries={:8} (pruned={:7}) | mem={:6.2} MB | BPB={:.5} (Δ={:+.5})",
            mph_ig32.total_entries(), mph_ig32.pruned_entries,
            mph_ig32.total_bytes() as f64 / 1048576.0, ev_ig32.bpb, ev_ig32.bpb - ev_open.bpb
        );
    }
    Ok(())
}

struct CorpusSpec<'a> {
    name: &'a str,
    train_rel: &'a str,
    test_targets: &'a [(&'a str, &'a str)],
    n_blocks: usize,
    stride: usize,
    sketch_min: u64,
    prune_high: u32,
    n_trees: usize,
    depth: usize,
    run_sharded_cold: bool,
    cold_lru_pages: usize,
}

fn format_variant_json(
    label: &str,
    entries: usize,
    pruned_entries: usize,
    mem_bytes: usize,
    forest_bytes: usize,
    occupancy: f64,
    overflow_pct: f64,
    ev: &LmEvalMetrics,
) -> String {
    let mem_mb = mem_bytes as f64 / 1_048_576.0;
    let f_mb = forest_bytes as f64 / 1_048_576.0;
    let bpe = if entries > 0 { mem_bytes as f64 / entries as f64 } else { 0.0 };
    format!(
        "{{\"variant\": {}, \"occupied_entries\": {}, \"pruned_entries\": {}, \"table_mem_mb\": {:.3}, \"forest_mem_mb\": {:.3}, \"total_mem_mb\": {:.3}, \"bytes_per_occupied_entry\": {:.2}, \"slot_occupancy\": {:.4}, \"overflow_pct\": {:.4}, \"test_bytes\": {}, \"bpb\": {:.5}, \"bpb_sel80_pre\": {:.5}, \"top1_acc_all\": {:.5}, \"top1_acc_sel80_pre\": {:.5}, \"hc80_acc\": {:.5}, \"us_per_byte\": {:.3}, \"bps\": {:.1}, \"avg_comps_per_byte\": {:.1}, \"core_flops_per_byte\": 0}}",
        json_escape(label), entries, pruned_entries, mem_mb, f_mb, mem_mb + f_mb, bpe,
        occupancy, overflow_pct, ev.bytes, ev.bpb, ev.bpb_sel80_pre, ev.top1_acc_all,
        ev.top1_acc_sel80_pre, ev.hc80_acc, ev.us_per_byte, ev.bps, ev.avg_comps_per_byte
    )
}

fn run_one_corpus_compression(root: &Path, spec: &CorpusSpec) -> Result<String, String> {
    let t_all = Instant::now();
    let tr_path = root.join(spec.train_rel);
    let raw_tr = fs::read(&tr_path).map_err(|e| format!("Read {}: {}", spec.train_rel, e))?;
    let tr_sha = sha256_file(&tr_path)?;
    let tr_docs = split_into_blocks(&raw_tr, spec.n_blocks);

    let mut test_sets: Vec<(&str, String, Vec<DocBytes>)> = Vec::new();
    for &(tname, trel) in spec.test_targets {
        let tp = root.join(trel);
        let r = fs::read(&tp).map_err(|e| format!("Read {}: {}", trel, e))?;
        let sha = sha256_file(&tp)?;
        test_sets.push((tname, sha, split_eval_docs(&r, 100)));
    }

    println!(
        "\n=== COMPRESSION BENCHMARK [{}] | train={} B ({} blocks, stride={}, sketch={}, prune={}) ===",
        spec.name, raw_tr.len(), tr_docs.len(), spec.stride, spec.sketch_min, spec.prune_high
    );

    let sketch_log2 = if raw_tr.len() > 30_000_000 { 28 } else if raw_tr.len() > 8_000_000 { 27 } else { 26 };
    let t_m0 = Instant::now();
    let mem_lobo = LoboBitMemory09::build(&tr_docs, spec.sketch_min, sketch_log2);
    let build_lobo_secs = t_m0.elapsed().as_secs_f64();

    let t_ex0 = Instant::now();
    let (xs, ys) = mem_lobo.extract_lobo_dataset(&tr_docs, spec.stride, None);
    let extract_secs = t_ex0.elapsed().as_secs_f64();

    let t_f0 = Instant::now();
    let forests: [Forest; 8] = std::array::from_fn(|k| {
        train_classic_forest_parallel(
            &xs[k], &ys[k], ys[k].len(), N_FEATS_09, 1,
            spec.n_trees, spec.depth, 14, 24, 1729 + (k as u64) * 1000,
        )
    });
    let forest_secs = t_f0.elapsed().as_secs_f64();
    let forest_bytes: usize = forests.iter().map(|f| f.byte_size()).sum();
    drop((xs, ys));

    // Train IG-Pruning-Consistent LOBO forests strictly on training blocks (zero test leakage, zero train/test mismatch!)
    let t_ig_tr0 = Instant::now();
    let (xs_ig, ys_ig) = mem_lobo.extract_lobo_dataset(
        &tr_docs,
        spec.stride,
        Some((LOCKED_IG_THRESH, LOCKED_IG_MAX_DELTA)),
    );
    let forests_ig: [Forest; 8] = std::array::from_fn(|k| {
        train_classic_forest_parallel(
            &xs_ig[k], &ys_ig[k], ys_ig[k].len(), N_FEATS_09, 1,
            spec.n_trees, spec.depth, 14, 24, 1729 + (k as u64) * 1000,
        )
    });
    let forest_ig_secs = t_ig_tr0.elapsed().as_secs_f64();
    let forest_ig_bytes: usize = forests_ig.iter().map(|f| f.byte_size()).sum();
    drop((xs_ig, ys_ig));

    let min_counts = [1, 1, spec.prune_high.min(2), spec.prune_high, spec.prune_high, 1, 1, spec.prune_high];
    let flat = mem_lobo.into_flat(min_counts);
    println!(
        "  Trained LOBO+Forests ({}x d{}, {:.2} MB; IG-matched {:.2} MB in {:.1}s) | base={:.1}s (mem={:.1}s, ex={:.1}s, trees={:.1}s)",
        spec.n_trees, spec.depth, forest_bytes as f64 / 1_048_576.0,
        forest_ig_bytes as f64 / 1_048_576.0, forest_ig_secs,
        build_lobo_secs + extract_secs + forest_secs, build_lobo_secs, extract_secs, forest_secs
    );

    // 1. Evaluate v0.6.1 Open-Addr 8B/slot baseline and DROP immediately!
    let t_o0 = Instant::now();
    let mut open = OpenAddrMemory::from_flat(&flat);
    let open_build_secs = t_o0.elapsed().as_secs_f64();
    let open_entries = open.total_entries();
    let open_bytes = open.total_bytes();
    let open_occ = open_entries as f64
        / (256 + 65536 + open.maps.iter().map(|m| m.slots.len()).sum::<usize>()).max(1) as f64;
    let mut ev_open_list = Vec::new();
    for (tname, _, te_docs) in &test_sets {
        let ev = evaluate_reader(&mut open, &forests, te_docs);
        println!(
            "  [Open-Addr 8B]    {:12} | {:8} ent | {:7.2} MB ({:5.2} B/e) | BPB={:.5} | sel80={:.5} | top1_80={:.2}% | {:5.1} µs/B",
            tname, open_entries, open_bytes as f64 / 1_048_576.0, open_bytes as f64 / open_entries as f64,
            ev.bpb, ev.bpb_sel80_pre, ev.top1_acc_sel80_pre * 100.0, ev.us_per_byte
        );
        ev_open_list.push(ev);
    }
    drop(open);

    // 2. Evaluate ALANA 0.9 MPH-4B (unpruned) and DROP immediately!
    let t_p0 = Instant::now();
    let mut mph = MphMemory09::from_flat_unpruned(&flat, LOCKED_CODEC);
    let mph_build_secs = t_p0.elapsed().as_secs_f64();
    let mph_entries = mph.total_entries();
    let mph_bytes = mph.total_bytes();
    let mph_occ = mph.mean_occupancy();
    let mph_ovf = mph.mean_overflow_pct();
    let mut ev_mph_list = Vec::new();
    for (ti, (tname, _, te_docs)) in test_sets.iter().enumerate() {
        let ev = evaluate_reader(&mut mph, &forests, te_docs);
        println!(
            "  [MPH-4B]          {:12} | {:8} ent | {:7.2} MB ({:5.2} B/e, occ={:.3}, ovf={:.3}%) | BPB={:.5} (Δ={:+.5}) | sel80={:.5} | {:5.1} µs/B | build={:.2}s",
            tname, mph_entries, mph_bytes as f64 / 1_048_576.0, mph_bytes as f64 / mph_entries as f64,
            mph_occ, mph_ovf, ev.bpb, ev.bpb - ev_open_list[ti].bpb, ev.bpb_sel80_pre, ev.us_per_byte, mph_build_secs
        );
        ev_mph_list.push(ev);
    }
    drop(mph);

    // 3. Evaluate ALANA 0.9 MPH-4B + Stolcke Info-Gain Pruning (with IG-Matched LOBO forests!)
    let t_ig0 = Instant::now();
    let mut mph_ig = MphMemory09::from_flat_ig_pruned(&flat, LOCKED_CODEC, LOCKED_IG_THRESH, LOCKED_IG_MAX_DELTA);
    let mph_ig_build_secs = t_ig0.elapsed().as_secs_f64();
    let mph_ig_entries = mph_ig.total_entries();
    let mph_ig_pruned = mph_ig.pruned_entries;
    let mph_ig_bytes = mph_ig.total_bytes();
    let mph_ig_occ = mph_ig.mean_occupancy();
    let mph_ig_ovf = mph_ig.mean_overflow_pct();
    let mut ev_ig_list = Vec::new();
    for (ti, (tname, _, te_docs)) in test_sets.iter().enumerate() {
        let ev = evaluate_reader(&mut mph_ig, &forests_ig, te_docs);
        println!(
            "  [MPH-4B+IG]       {:12} | {:8} ent (pruned {:7}) | {:7.2} MB ({:5.2} B/e) | BPB={:.5} (Δ={:+.5}) | sel80={:.5} | {:5.1} µs/B | build={:.2}s",
            tname, mph_ig_entries, mph_ig_pruned, mph_ig_bytes as f64 / 1_048_576.0,
            mph_ig_bytes as f64 / mph_ig_entries as f64,
            ev.bpb, ev.bpb - ev_open_list[ti].bpb, ev.bpb_sel80_pre, ev.us_per_byte, mph_ig_build_secs
        );
        ev_ig_list.push(ev);
    }
    drop(flat);

    // 4. Optional ShardedColdStore evaluation (hot ord0..ord4+skip1+word_cur+forests_ig in RAM, cold ord5/ord6/word_prev on disk)
    let mut sharded_json_per_test: Vec<String> = vec!["null".into(); test_sets.len()];
    if spec.run_sharded_cold {
        let cold_path = root
            .join("resultados")
            .join("v09")
            .join(format!("_tmp_cold_{}.bin", spec.name));
        let hot_ram_bytes = mph_ig.hot_only_bytes() + forest_ig_bytes;
        for (ti, (tname, _, te_docs)) in test_sets.iter().enumerate() {
            let cold = ShardedColdStore::write_and_open(
                &cold_path,
                [&mph_ig.maps[3], &mph_ig.maps[4], &mph_ig.maps[7]],
                LOCKED_CODEC,
                spec.cold_lru_pages,
            )?;
            let cold_disk_mb = cold.disk_bytes() as f64 / 1_048_576.0;
            let lru_ram_mb = cold.ram_overhead_bytes() as f64 / 1_048_576.0;
            let total_hot_ram_mb = (hot_ram_bytes + cold.ram_overhead_bytes()) as f64 / 1_048_576.0;
            let mut hybrid = ShardedHybridMemory {
                hot: &mph_ig,
                cold,
            };
            let ev_cold = evaluate_reader(&mut hybrid, &forests_ig, te_docs);
            let (hits, misses, hit_rate) = hybrid.cold.cache_stats();
            let bpb_diff = (ev_cold.bpb - ev_ig_list[ti].bpb).abs();
            println!(
                "  [ShardedCold]     {:12} | hot_RAM={:6.2} MB (lru={:.2} MB) | cold_disk={:6.2} MB | BPB={:.5} (|Δ|={:.2e}) | LRU_hit={:.2}% (misses={}) | {:6.1} µs/B",
                tname, total_hot_ram_mb, lru_ram_mb, cold_disk_mb, ev_cold.bpb, bpb_diff, hit_rate, misses, ev_cold.us_per_byte
            );
            sharded_json_per_test[ti] = format!(
                "{{\"hot_tables_plus_forests_mb\": {:.3}, \"lru_cache_mb\": {:.3}, \"total_hot_ram_mb\": {:.3}, \"cold_disk_mb\": {:.3}, \"bpb\": {:.5}, \"bpb_abs_diff_vs_ram_mph\": {:.8}, \"bit_exact_match\": {}, \"lru_hits\": {}, \"lru_misses\": {}, \"lru_hit_rate_pct\": {:.2}, \"us_per_byte\": {:.3}, \"bps\": {:.1}}}",
                hot_ram_bytes as f64 / 1_048_576.0, lru_ram_mb, total_hot_ram_mb, cold_disk_mb,
                ev_cold.bpb, bpb_diff, bpb_diff < 1e-9, hits, misses, hit_rate, ev_cold.us_per_byte, ev_cold.bps
            );
        }
        let _ = fs::remove_file(&cold_path);
    }
    drop(mph_ig);

    // Format per-test-target JSON with 2,000-doc paired bootstraps!
    let mut test_json_parts = Vec::new();
    for (ti, (tname, tsha, te_docs)) in test_sets.iter().enumerate() {
        let (d_m_o, lo_m_o, hi_m_o, p_m_o) =
            paired_doc_bpb_bootstrap(&ev_mph_list[ti].doc_bits_bytes, &ev_open_list[ti].doc_bits_bytes, 2000, 95001 + ti as u64);
        let (d_ig_o, lo_ig_o, hi_ig_o, p_ig_o) =
            paired_doc_bpb_bootstrap(&ev_ig_list[ti].doc_bits_bytes, &ev_open_list[ti].doc_bits_bytes, 2000, 96001 + ti as u64);
        let (d_ig_m, lo_ig_m, hi_ig_m, p_ig_m) =
            paired_doc_bpb_bootstrap(&ev_ig_list[ti].doc_bits_bytes, &ev_mph_list[ti].doc_bits_bytes, 2000, 97001 + ti as u64);

        let ratio_mph = open_bytes as f64 / mph_bytes.max(1) as f64;
        let ratio_ig = open_bytes as f64 / mph_ig_bytes.max(1) as f64;

        test_json_parts.push(format!(
            "    {{\n      \"test_name\": {}, \"test_sha256\": {}, \"test_docs\": {},\n      \"open_addr_8b\": {},\n      \"mph_4b\": {},\n      \"mph_4b_ig_pruned\": {},\n      \"sharded_cold\": {},\n      \"compression_ratio_mph_vs_open\": {:.3},\n      \"compression_ratio_ig_vs_open\": {:.3},\n      \"boot_mph_vs_open\": {{\"diff_bpb\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"p_mph_better\": {:.4}}},\n      \"boot_ig_vs_open\": {{\"diff_bpb\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"p_ig_better\": {:.4}}},\n      \"boot_ig_vs_mph\": {{\"diff_bpb\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"p_ig_better\": {:.4}}}\n    }}",
            json_escape(tname), json_escape(tsha), te_docs.len(),
            format_variant_json("v0.6.1 Open-Addr 8B", open_entries, 0, open_bytes, forest_bytes, open_occ, 0.0, &ev_open_list[ti]),
            format_variant_json("ALANA 0.9 MPH-4B", mph_entries, 0, mph_bytes, forest_bytes, mph_occ, mph_ovf, &ev_mph_list[ti]),
            format_variant_json("ALANA 0.9 MPH-4B + IG Prune", mph_ig_entries, mph_ig_pruned, mph_ig_bytes, forest_ig_bytes, mph_ig_occ, mph_ig_ovf, &ev_ig_list[ti]),
            sharded_json_per_test[ti],
            ratio_mph, ratio_ig,
            d_m_o, lo_m_o, hi_m_o, p_m_o,
            d_ig_o, lo_ig_o, hi_ig_o, p_ig_o,
            d_ig_m, lo_ig_m, hi_ig_m, p_ig_m
        ));
    }

    Ok(format!(
        "  {{\n    \"corpus\": {}, \"train_bytes\": {}, \"train_sha256\": {}, \"train_blocks\": {}, \"stride\": {}, \"sketch_min\": {}, \"prune_high\": {}, \"n_trees\": {}, \"depth\": {},\n    \"build_secs\": {{\"lobo_mem\": {:.2}, \"extract\": {:.2}, \"forests\": {:.2}, \"open_addr\": {:.2}, \"mph_4b\": {:.2}, \"mph_4b_ig\": {:.2}, \"total\": {:.2}}},\n    \"evaluations\": [\n{}\n    ]\n  }}",
        json_escape(spec.name), raw_tr.len(), json_escape(&tr_sha), tr_docs.len(),
        spec.stride, spec.sketch_min, spec.prune_high, spec.n_trees, spec.depth,
        build_lobo_secs, extract_secs, forest_secs, open_build_secs, mph_build_secs, mph_ig_build_secs,
        t_all.elapsed().as_secs_f64(),
        test_json_parts.join(",\n")
    ))
}

pub fn run_mph_compression_benchmark(root: &Path) -> Result<(), String> {
    let specs = [
        CorpusSpec {
            name: "es_gsd",
            train_rel: "datos_v06/es_gsd_train.txt",
            test_targets: &[
                ("es_ancora", "datos_v06/es_ancora_test.txt"),
                ("es_coser", "datos_v06/es_coser_test.txt"),
            ],
            n_blocks: 24,
            stride: 7,
            sketch_min: 1,
            prune_high: 2,
            n_trees: 48,
            depth: 12,
            run_sharded_cold: true,
            cold_lru_pages: 512, // 2.0 MB bounded LRU page cache!
        },
        CorpusSpec {
            name: "wikitext2",
            train_rel: "datos_v06/wikitext2_train.txt",
            test_targets: &[("wikitext2", "datos_v06/wikitext2_test.txt")],
            n_blocks: 24,
            stride: 29,
            sketch_min: 2,
            prune_high: 2,
            n_trees: 48,
            depth: 12,
            run_sharded_cold: true,
            cold_lru_pages: 1024, // 4.0 MB bounded LRU page cache!
        },
        CorpusSpec {
            name: "text8_100m",
            train_rel: "datos_v06/text8_train.txt",
            test_targets: &[("text8_5m", "datos_v06/text8_test.txt")],
            n_blocks: 25,
            stride: 197,
            sketch_min: 3,
            prune_high: 3,
            n_trees: 48,
            depth: 12,
            run_sharded_cold: false, // 5M bytes x disk seek would be slow; full-RAM MPH already <= 220 MB!
            cold_lru_pages: 0,
        },
    ];

    let mut corpus_jsons = Vec::new();
    for spec in &specs {
        corpus_jsons.push(run_one_corpus_compression(root, spec)?);
    }

    let json = format!(
        "{{\n  \"version\": \"ALANA 0.9b\",\n  \"core_flops\": 0,\n  \"codec\": \"LogLut6_4B_tag16\",\n  \"ig_threshold\": {},\n  \"ig_max_delta\": {},\n  \"corpora\": [\n{}\n  ]\n}}\n",
        LOCKED_IG_THRESH,
        LOCKED_IG_MAX_DELTA,
        corpus_jsons.join(",\n")
    );

    let out_dir = root.join("resultados").join("v09");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let out_path = out_dir.join("bench_mph_compression.json");
    fs::write(&out_path, json).map_err(|e| e.to_string())?;
    println!("\nWrote {}", out_path.display());
    Ok(())
}
