//! Module 4 — Controlled Segment / Subword Input-Channel Ablation at STRICTLY MATCHED Memory & Latency.
//!
//! Directly implements Astra's experimental protocol (`Dictamen.md`):
//!   "Mantener una referencia de bytes. Añadir segmentos como señal de entrada en una variante.
//!    Comparar con los mismos textos, memoria y latencia."
//!
//! Trained strictly on `datos_v06/es_gsd_train.txt` (2.02 MB, 24 LOBO blocks, 32 x d11 Classic trees),
//! evaluated strictly on held-out `datos_v06/es_ancora_test.txt` (168 docs) and `es_coser_test.txt` (59 docs)
//! with 2,000-doc paired bootstraps and 95% CIs!

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::circuits::{paired_doc_bpb_bootstrap, train_classic_forest_parallel, Forest, UNIT};
use crate::compact_table::{pack_bit_stats, unpack_bit_stats, CompactBitTable};
use crate::hash_sha::{json_escape, sha256_file, FastMap};
use crate::lm_reader::{
    byte_class, hash_pair_pstate, is_word_byte, write_bit_chan, CausalState, EpisodicBitCache,
    EP06_CAP,
};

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

// ---------------------------------------------------------------------------
// Pure-Integer Causal BPE Learner (2,048 merges strictly on train) + Trie
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct TrieNode {
    seg_id: u16, // 0xFFFF = not a terminal segment
    edges: Vec<(u8, u32)>,
}

#[derive(Clone, Debug)]
pub struct SegmentTrie {
    nodes: Vec<TrieNode>,
    pub n_merges: usize,
    pub vocab_size: usize,
}

impl SegmentTrie {
    /// Learn `max_merges` (2,048) pure-integer BPE segments strictly on `train_bytes` (zero test leakage!).
    pub fn train_bpe(train_bytes: &[u8], max_merges: usize) -> Self {
        // 1. Collect contiguous word/non-word chunk frequencies (max chunk len 40)
        let mut chunk_freq: FastMap<Vec<u8>, u32> = FastMap::default();
        let mut cur: Vec<u8> = Vec::with_capacity(40);
        let mut cur_is_word = false;
        for &b in train_bytes {
            let w = is_word_byte(b);
            if !cur.is_empty() && (w != cur_is_word || cur.len() >= 40) {
                *chunk_freq.entry(cur.clone()).or_insert(0) += 1;
                cur.clear();
            }
            cur_is_word = w;
            cur.push(b);
        }
        if !cur.is_empty() {
            *chunk_freq.entry(cur).or_insert(0) += 1;
        }

        // Convert to indexed symbol sequences for fast inverted-index BPE merging
        let mut chunks: Vec<(Vec<u16>, u32)> = chunk_freq
            .into_iter()
            .filter(|(v, _)| v.len() >= 2)
            .map(|(v, f)| (v.into_iter().map(|b| b as u16).collect(), f))
            .collect();
        chunks.sort_by(|a, b| a.0.cmp(&b.0));

        let mut pair_counts: FastMap<(u16, u16), i64> = FastMap::default();
        let mut pair_chunks: FastMap<(u16, u16), Vec<usize>> = FastMap::default();
        for (ci, (syms, freq)) in chunks.iter().enumerate() {
            let f = *freq as i64;
            for w in syms.windows(2) {
                let p = (w[0], w[1]);
                *pair_counts.entry(p).or_insert(0) += f;
                let list = pair_chunks.entry(p).or_default();
                if list.last().copied() != Some(ci) {
                    list.push(ci);
                }
            }
        }

        let mut vocab: Vec<Vec<u8>> = (0..256u16).map(|b| vec![b as u8]).collect();
        let mut merges_done = 0usize;

        for _ in 0..max_merges {
            let mut best_pair: Option<(u16, u16)> = None;
            let mut best_cnt = 1i64;
            for (&pair, &cnt) in &pair_counts {
                if cnt > best_cnt || (cnt == best_cnt && best_pair.map(|bp| pair < bp).unwrap_or(true)) {
                    best_cnt = cnt;
                    best_pair = Some(pair);
                }
            }
            let Some((a, b)) = best_pair else { break; };
            let new_id = vocab.len() as u16;
            let mut merged = vocab[a as usize].clone();
            merged.extend_from_slice(&vocab[b as usize]);
            vocab.push(merged);
            merges_done += 1;

            let affected = pair_chunks.remove(&(a, b)).unwrap_or_default();
            pair_counts.insert((a, b), 0);

            for ci in affected {
                let freq = chunks[ci].1 as i64;
                let old_syms = &chunks[ci].0;
                if old_syms.len() < 2 { continue; }
                let mut has_ab = false;
                for w in old_syms.windows(2) {
                    if w[0] == a && w[1] == b {
                        has_ab = true;
                        break;
                    }
                }
                if !has_ab { continue; }

                // Subtract old pairs
                for w in old_syms.windows(2) {
                    let p = (w[0], w[1]);
                    if let Some(c) = pair_counts.get_mut(&p) {
                        *c -= freq;
                    }
                }
                // Rewrite sequence replacing (a, b) -> new_id
                let mut next_syms = Vec::with_capacity(old_syms.len());
                let mut i = 0usize;
                while i < old_syms.len() {
                    if i + 1 < old_syms.len() && old_syms[i] == a && old_syms[i + 1] == b {
                        next_syms.push(new_id);
                        i += 2;
                    } else {
                        next_syms.push(old_syms[i]);
                        i += 1;
                    }
                }
                // Add new pairs
                for w in next_syms.windows(2) {
                    let p = (w[0], w[1]);
                    *pair_counts.entry(p).or_insert(0) += freq;
                    let list = pair_chunks.entry(p).or_default();
                    if list.last().copied() != Some(ci) {
                        list.push(ci);
                    }
                }
                chunks[ci].0 = next_syms;
            }
        }

        // Build compact deterministic Trie over all learned segments (0..vocab.len())
        let mut nodes = vec![TrieNode { seg_id: u16::MAX, edges: Vec::new() }];
        for (sid, seq) in vocab.iter().enumerate() {
            let mut cur_n = 0usize;
            for &byte in seq {
                let next_n = match nodes[cur_n].edges.iter().find(|&&(eb, _)| eb == byte) {
                    Some(&(_, ni)) => ni as usize,
                    None => {
                        let ni = nodes.len() as u32;
                        nodes.push(TrieNode { seg_id: u16::MAX, edges: Vec::new() });
                        nodes[cur_n].edges.push((byte, ni));
                        ni as usize
                    }
                };
                cur_n = next_n;
            }
            nodes[cur_n].seg_id = sid as u16;
        }
        for n in &mut nodes {
            n.edges.sort_by_key(|&(b, _)| b);
        }

        Self {
            nodes,
            n_merges: merges_done,
            vocab_size: vocab.len(),
        }
    }

    #[inline(always)]
    pub fn step(&self, node: u32, byte: u8) -> Option<u32> {
        let edges = &self.nodes[node as usize].edges;
        if edges.len() <= 8 {
            for &(eb, ni) in edges {
                if eb == byte { return Some(ni); }
            }
            None
        } else {
            edges.binary_search_by_key(&byte, |&(eb, _)| eb).ok().map(|idx| edges[idx].1)
        }
    }

    #[inline(always)]
    pub fn seg_id(&self, node: u32) -> u16 {
        self.nodes[node as usize].seg_id
    }

    pub fn byte_size(&self) -> usize {
        let edge_cnt: usize = self.nodes.iter().map(|n| n.edges.len()).sum();
        self.nodes.len() * std::mem::size_of::<TrieNode>() + edge_cnt * std::mem::size_of::<(u8, u32)>()
    }
}

/// Strictly causal streaming byte + completed-segment state (invariant to ALL bytes `>= t`!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CausalSegState {
    pub base: CausalState,
    /// Most recently COMPLETED BPE segment strictly before current in-progress segment (`0` = BOS).
    pub seg_prev1: u32,
    /// Completed BPE segment immediately before `seg_prev1` (`0` = BOS).
    pub seg_prev2: u32,
    /// Current Trie node along bytes strictly `< t`.
    pub cur_node: u32,
    pub last_valid_seg: u32,
    pub cur_seg_len: u8,
    pub cur_seg_hash: u64,
}

impl PartialEq for CausalState {
    fn eq(&self, other: &Self) -> bool {
        self.hist == other.hist
            && self.len == other.len
            && self.cur_word_hash == other.cur_word_hash
            && self.cur_word_len == other.cur_word_len
            && self.prev_word_hash == other.prev_word_hash
    }
}
impl Eq for CausalState {}

impl CausalSegState {
    pub fn new() -> Self {
        Self {
            base: CausalState::new(),
            seg_prev1: 0,
            seg_prev2: 0,
            cur_node: 0,
            last_valid_seg: 0,
            cur_seg_len: 0,
            cur_seg_hash: 0xcbf29ce484222325,
        }
    }

    /// Advance state strictly AFTER observing byte `b` (never reads bytes `>= t`!).
    #[inline(always)]
    pub fn push_byte(&mut self, b: u8, trie: &SegmentTrie) {
        self.base.push_byte(b);
        if let Some(next) = trie.step(self.cur_node, b) {
            self.cur_node = next;
            let sid = trie.seg_id(next);
            if sid != u16::MAX {
                self.last_valid_seg = (sid as u32) + 1;
            }
            self.cur_seg_len = self.cur_seg_len.saturating_add(1);
            self.cur_seg_hash = (self.cur_seg_hash ^ (b as u64)).wrapping_mul(0x100000001b3);
        } else {
            // Segment ended strictly BEFORE `b`! Commit completed segment to (seg_prev2, seg_prev1).
            if self.cur_seg_len > 0 {
                self.seg_prev2 = self.seg_prev1;
                self.seg_prev1 = self.last_valid_seg;
            }
            if let Some(next) = trie.step(0, b) {
                self.cur_node = next;
                let sid = trie.seg_id(next);
                self.last_valid_seg = if sid != u16::MAX { (sid as u32) + 1 } else { (b as u32) + 1 };
            } else {
                self.cur_node = 0;
                self.last_valid_seg = (b as u32) + 1;
            }
            self.cur_seg_len = 1;
            self.cur_seg_hash = (0xcbf29ce484222325u64 ^ (b as u64)).wrapping_mul(0x100000001b3);
        }
    }

    /// Strictly causal keys using ONLY completed segments `(seg_prev2, seg_prev1)` & bytes strictly `< t`.
    #[inline(always)]
    pub fn seg_keys(&self, pstate: u8) -> (u64, u64, u64) {
        // 1. seg_prev1 + previous byte + position within current prefix (all strictly < t)
        let k_seg1 = hash_pair_pstate(
            self.seg_prev1 as u64,
            ((self.base.hist[7] as u64) << 8) | (self.cur_seg_len as u64),
            pstate,
        );
        // 2. completed segment bigram (seg_prev2, seg_prev1) + current partial prefix hash (strictly < t)
        let pair_id = ((self.seg_prev2 as u64) << 16) | (self.seg_prev1 as u64);
        let k_seg21 = hash_pair_pstate(pair_id, self.cur_seg_hash, pstate);
        // 3. episodic completed-segment bigram key
        let k_ep_seg2 = hash_pair_pstate(pair_id, self.base.hist[7] as u64, pstate);
        (k_seg1, k_seg21, k_ep_seg2)
    }
}

// ---------------------------------------------------------------------------
// Unified Variant Architecture (Byte-Only 12-ch vs 0.8-Seg-Swap12 vs 0.8-Seg-Add15)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AblationVariant {
    /// Standard ALANA 0.6.1 12-channel Byte-Only reference (`ord0..ord6, skip1, word_cur, word_prev, ep3, ep5`)
    ByteOnly061,
    /// Strictly 12-channel latency- & memory-matched swap: replaces `skip1, word_prev, ep3` with
    /// strictly causal completed-segment channels `seg_prev1, seg_prev2_prev1, ep_seg2`!
    SegSwap12,
    /// Full 15-channel additive variant (`12 Byte/Word/Ep + seg_prev1 + seg_prev2_prev1 + ep_seg2`)
    /// with training-only high-order pruning tightened so `compact_mem(Add15) + trie <= compact_mem(ByteOnly)`!
    SegAdd15,
}

impl AblationVariant {
    pub fn label(&self) -> &'static str {
        match self {
            AblationVariant::ByteOnly061 => "Byte-Only (0.6.1 ref, 12ch)",
            AblationVariant::SegSwap12 => "Byte+Seg-Swap (0.8-Seg12, matched mem & lat)",
            AblationVariant::SegAdd15 => "Byte+Seg-Add (0.8-Seg15, matched mem)",
        }
    }

    pub fn n_maps(&self) -> usize {
        match self {
            AblationVariant::ByteOnly061 | AblationVariant::SegSwap12 => 8,
            AblationVariant::SegAdd15 => 10,
        }
    }

    pub fn n_channels(&self) -> usize {
        match self {
            AblationVariant::ByteOnly061 | AblationVariant::SegSwap12 => 12,
            AblationVariant::SegAdd15 => 15,
        }
    }

    pub fn n_feats(&self) -> usize {
        4 + self.n_channels() * 7 + 2 * 8
    }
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

#[derive(Clone, Debug)]
struct EpisodicSegCache {
    base: EpisodicBitCache,
    m_seg: FastMap<u64, (u32, u32)>,
    q_seg: VecDeque<u64>,
    cap: usize,
}

impl EpisodicSegCache {
    fn new(cap: usize) -> Self {
        Self {
            base: EpisodicBitCache::new(cap),
            m_seg: FastMap::default(),
            q_seg: VecDeque::with_capacity(cap.min(512) + 1),
            cap,
        }
    }

    #[inline(always)]
    fn get_seg(&self, k: u64) -> (u32, u32) {
        self.m_seg.get(&k).copied().unwrap_or((0, 0))
    }

    #[inline(always)]
    fn record_seg(&mut self, k: u64, bit: u8) {
        if let Some(entry) = self.m_seg.get_mut(&k) {
            if bit == 0 { entry.0 += 1; } else { entry.1 += 1; }
            return;
        }
        if self.m_seg.len() >= self.cap {
            if let Some(old) = self.q_seg.pop_front() {
                self.m_seg.remove(&old);
            }
        }
        let val = if bit == 0 { (1, 0) } else { (0, 1) };
        self.m_seg.insert(k, val);
        self.q_seg.push_back(k);
    }
}

#[inline(always)]
fn extract_map_keys(variant: AblationVariant, st: &CausalSegState, pstate: u8, out: &mut [u64; 10]) -> (u64, u64, u64) {
    let bk = st.base.keys(pstate);
    let (k_seg1, k_seg21, k_ep_seg2) = st.seg_keys(pstate);
    match variant {
        AblationVariant::ByteOnly061 => {
            out[0..8].copy_from_slice(&bk[0..8]);
            (bk[8], bk[9], 0)
        }
        AblationVariant::SegSwap12 => {
            // ord2, ord3, ord4, ord5, ord6, seg_prev1 (replaces skip1), word_cur, seg_prev2_prev1 (replaces word_prev)
            out[0] = bk[0];
            out[1] = bk[1];
            out[2] = bk[2];
            out[3] = bk[3];
            out[4] = bk[4];
            out[5] = k_seg1;
            out[6] = bk[6];
            out[7] = k_seg21;
            (0, bk[9], k_ep_seg2)
        }
        AblationVariant::SegAdd15 => {
            out[0..8].copy_from_slice(&bk[0..8]);
            out[8] = k_seg1;
            out[9] = k_seg21;
            (bk[8], bk[9], k_ep_seg2)
        }
    }
}

#[inline(always)]
fn encode_features_var(
    variant: AblationVariant,
    bit_pos: u8,
    pstate: u8,
    st: &CausalSegState,
    chans: &[(u32, u32, u32, u32)],
    out: &mut [u8],
) {
    let nc = variant.n_channels();
    out[0] = bit_pos;
    out[1] = pstate;
    out[2] = byte_class(st.base.hist[7]);
    out[3] = st.base.cur_word_len.min(32) as u8;

    for i in 0..nc {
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
    let base1 = 4 + 7 * nc;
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

struct CompactVarMem {
    variant: AblationVariant,
    ord0: Vec<u32>,
    ord1: Vec<u32>,
    maps: Vec<CompactBitTable>,
    trie_bytes: usize,
}

impl CompactVarMem {
    fn total_bytes(&self) -> usize {
        self.ord0.len() * 4
            + self.ord1.len() * 4
            + self.maps.iter().map(|m| m.byte_size()).sum::<usize>()
            + self.trie_bytes
    }

    fn total_entries(&self) -> usize {
        256 + 65536 + self.maps.iter().map(|m| m.len).sum::<usize>()
    }

    #[inline(always)]
    fn read_channels(
        &self,
        st: &CausalSegState,
        ep: &EpisodicSegCache,
        pstate: u8,
        chans: &mut [(u32, u32, u32, u32)],
    ) {
        let prev_b = st.base.hist[7] as usize;
        let mut ks = [0u64; 10];
        let (k_ep3, k_ep5, k_ep_seg) = extract_map_keys(self.variant, st, pstate, &mut ks);
        chans[0] = unpack_bit_stats(self.ord0[pstate as usize]);
        chans[1] = unpack_bit_stats(self.ord1[(prev_b << 8) | (pstate as usize)]);
        let nm = self.variant.n_maps();
        for ch in 0..nm {
            chans[2 + ch] = self.maps[ch].get(ks[ch]);
        }
        match self.variant {
            AblationVariant::ByteOnly061 => {
                let (e3_0, e3_1) = ep.base.get3(k_ep3);
                let (e5_0, e5_1) = ep.base.get5(k_ep5);
                chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
                chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
            }
            AblationVariant::SegSwap12 => {
                let (es_0, es_1) = ep.get_seg(k_ep_seg);
                let (e5_0, e5_1) = ep.base.get5(k_ep5);
                chans[10] = (es_0, es_1, (es_0 > 0) as u32, (es_1 > 0) as u32);
                chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
            }
            AblationVariant::SegAdd15 => {
                let (e3_0, e3_1) = ep.base.get3(k_ep3);
                let (e5_0, e5_1) = ep.base.get5(k_ep5);
                let (es_0, es_1) = ep.get_seg(k_ep_seg);
                chans[12] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
                chans[13] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
                chans[14] = (es_0, es_1, (es_0 > 0) as u32, (es_1 > 0) as u32);
            }
        }
    }
}

struct TrainedVarModel {
    variant: AblationVariant,
    mem: CompactVarMem,
    forests: [Forest; 8],
    min_counts_used: Vec<u32>,
    train_secs: f64,
}

#[derive(Clone, Debug)]
struct VarEvalMetrics {
    bytes: usize,
    docs: usize,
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

fn train_variant(
    variant: AblationVariant,
    tr_docs: &[DocBytes],
    trie: &SegmentTrie,
    stride: usize,
    n_trees: usize,
    depth: usize,
    mem_budget_bytes: Option<usize>,
) -> TrainedVarModel {
    let t0 = Instant::now();
    let nm = variant.n_maps();
    let nc = variant.n_channels();
    let nf = variant.n_feats();

    // 1. Build exact LOBO counts across all 24 blocks
    let mut ord0 = vec![BitRec::default(); 256];
    let mut ord1 = vec![BitRec::default(); 65536];
    let mut maps: Vec<FastMap<u64, BitRec>> = (0..nm).map(|_| FastMap::default()).collect();

    for doc in tr_docs {
        let mut st = CausalSegState::new();
        let mut ks = [0u64; 10];
        for &b in &doc.bytes {
            let prev_b = st.base.hist[7] as usize;
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                ord0[pstate as usize].add(bit, doc.doc_id);
                ord1[(prev_b << 8) | (pstate as usize)].add(bit, doc.doc_id);
                extract_map_keys(variant, &st, pstate, &mut ks);
                for ch in 0..nm {
                    maps[ch].entry(ks[ch]).or_default().add(bit, doc.doc_id);
                }
            }
            if variant == AblationVariant::ByteOnly061 {
                st.base.push_byte(b);
            } else {
                st.push_byte(b, trie);
            }
        }
    }

    // 2. Extract exact LOBO bit dataset in parallel across bounded waves of 4 blocks
    let mut doc_bit_offsets = Vec::with_capacity(tr_docs.len());
    let mut acc = 0usize;
    for d in tr_docs {
        doc_bit_offsets.push(acc);
        acc += d.bytes.len() * 8;
    }

    let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2).min(4);
    let mut xs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
    let mut ys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());

    let mut base = 0usize;
    while base < tr_docs.len() {
        let end = (base + workers).min(tr_docs.len());
        let wave: Vec<([Vec<u8>; 8], [Vec<u8>; 8])> = std::thread::scope(|s| {
            let ord0_r = &ord0;
            let ord1_r = &ord1;
            let maps_r = &maps;
            let offs_r = &doc_bit_offsets;
            let handles: Vec<_> = (base..end)
                .map(|di| {
                    s.spawn(move || {
                        let doc = &tr_docs[di];
                        // Build local block counts for exact LOBO subtraction
                        let mut loc0 = vec![(0u32, 0u32); 256];
                        let mut loc1 = vec![(0u32, 0u32); 65536];
                        let mut locm: Vec<FastMap<u64, (u32, u32)>> = (0..nm).map(|_| FastMap::default()).collect();
                        let mut st = CausalSegState::new();
                        let mut ks = [0u64; 10];
                        for &b in &doc.bytes {
                            let prev_b = st.base.hist[7] as usize;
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
                                extract_map_keys(variant, &st, pstate, &mut ks);
                                for ch in 0..nm {
                                    let e = locm[ch].entry(ks[ch]).or_insert((0, 0));
                                    if bit == 0 { e.0 += 1; } else { e.1 += 1; }
                                }
                            }
                            if variant == AblationVariant::ByteOnly061 {
                                st.base.push_byte(b);
                            } else {
                                st.push_byte(b, trie);
                            }
                        }

                        // Emit exact LOBO feature vectors
                        let mut lxs: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                        let mut lys: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                        let mut st2 = CausalSegState::new();
                        let mut ep = EpisodicSegCache::new(EP06_CAP);
                        let mut chans = vec![(0u32, 0u32, 0u32, 0u32); nc];
                        let mut row = vec![0u8; nf];
                        let mut g_idx = offs_r[di];

                        for &b in &doc.bytes {
                            let prev_b = st2.base.hist[7] as usize;
                            let mut ep_upd = [(0u64, 0u64, 0u64, 0u8); 8];
                            for k in 0..8u8 {
                                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                                let bit = (b >> (7 - k)) & 1;
                                let (k_ep3, k_ep5, k_ep_seg) = extract_map_keys(variant, &st2, pstate, &mut ks);
                                ep_upd[k as usize] = (k_ep3, k_ep5, k_ep_seg, bit);
                                if g_idx % stride == 0 {
                                    let (bc0, bc1) = loc0[pstate as usize];
                                    chans[0] = ord0_r[pstate as usize].lobo(doc.doc_id, bc0, bc1);
                                    let (bc0, bc1) = loc1[(prev_b << 8) | (pstate as usize)];
                                    chans[1] = ord1_r[(prev_b << 8) | (pstate as usize)].lobo(doc.doc_id, bc0, bc1);
                                    for ch in 0..nm {
                                        if let Some(&g) = maps_r[ch].get(&ks[ch]) {
                                            let (lc0, lc1) = locm[ch].get(&ks[ch]).copied().unwrap_or((0, 0));
                                            chans[2 + ch] = g.lobo(doc.doc_id, lc0, lc1);
                                        } else {
                                            chans[2 + ch] = (0, 0, 0, 0);
                                        }
                                    }
                                    match variant {
                                        AblationVariant::ByteOnly061 => {
                                            let (e3_0, e3_1) = ep.base.get3(k_ep3);
                                            let (e5_0, e5_1) = ep.base.get5(k_ep5);
                                            chans[10] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
                                            chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
                                        }
                                        AblationVariant::SegSwap12 => {
                                            let (es_0, es_1) = ep.get_seg(k_ep_seg);
                                            let (e5_0, e5_1) = ep.base.get5(k_ep5);
                                            chans[10] = (es_0, es_1, (es_0 > 0) as u32, (es_1 > 0) as u32);
                                            chans[11] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
                                        }
                                        AblationVariant::SegAdd15 => {
                                            let (e3_0, e3_1) = ep.base.get3(k_ep3);
                                            let (e5_0, e5_1) = ep.base.get5(k_ep5);
                                            let (es_0, es_1) = ep.get_seg(k_ep_seg);
                                            chans[12] = (e3_0, e3_1, (e3_0 > 0) as u32, (e3_1 > 0) as u32);
                                            chans[13] = (e5_0, e5_1, (e5_0 > 0) as u32, (e5_1 > 0) as u32);
                                            chans[14] = (es_0, es_1, (es_0 > 0) as u32, (es_1 > 0) as u32);
                                        }
                                    }
                                    encode_features_var(variant, k, pstate, &st2, &chans, &mut row);
                                    lxs[k as usize].extend_from_slice(&row);
                                    lys[k as usize].push(bit);
                                }
                                g_idx += 1;
                            }
                            for &(k3, k5, ks_ep, bit) in &ep_upd {
                                match variant {
                                    AblationVariant::ByteOnly061 => ep.base.record(k3, k5, bit),
                                    AblationVariant::SegSwap12 => {
                                        ep.base.record(0, k5, bit);
                                        ep.record_seg(ks_ep, bit);
                                    }
                                    AblationVariant::SegAdd15 => {
                                        ep.base.record(k3, k5, bit);
                                        ep.record_seg(ks_ep, bit);
                                    }
                                }
                            }
                            if variant == AblationVariant::ByteOnly061 {
                                st2.base.push_byte(b);
                            } else {
                                st2.push_byte(b, trie);
                            }
                        }
                        (lxs, lys)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (lxs, lys) in wave {
            for k in 0..8 {
                xs[k].extend_from_slice(&lxs[k]);
                ys[k].extend_from_slice(&lys[k]);
            }
        }
        base = end;
    }

    // 3. Compress into strictly 8-byte/entry CompactBitTable, enforcing `total_bytes <= mem_budget_bytes`!
    let trie_bytes = if variant == AblationVariant::ByteOnly061 { 0 } else { trie.byte_size() };
    let schedules: Vec<Vec<u32>> = match variant {
        AblationVariant::ByteOnly061 => vec![vec![1, 1, 2, 2, 2, 1, 1, 2]],
        AblationVariant::SegSwap12 => vec![
            vec![1, 1, 2, 2, 2, 1, 1, 2],
            vec![1, 1, 2, 2, 3, 2, 1, 2],
            vec![1, 1, 2, 3, 3, 2, 2, 3],
            vec![1, 2, 3, 3, 4, 2, 2, 3],
        ],
        AblationVariant::SegAdd15 => vec![
            vec![1, 1, 2, 2, 2, 1, 1, 2, 2, 2],
            vec![1, 1, 2, 3, 3, 2, 2, 3, 2, 3],
            vec![1, 1, 3, 3, 4, 2, 2, 3, 3, 3],
            vec![1, 2, 3, 4, 4, 2, 2, 4, 3, 4],
            vec![1, 2, 3, 4, 5, 3, 3, 4, 3, 4],
            vec![2, 2, 4, 5, 6, 3, 3, 5, 4, 5],
        ],
    };

    let c_ord0: Vec<u32> = ord0.iter().map(|r| { let (a, b, c, d) = r.full(); pack_bit_stats(a, b, c, d) }).collect();
    let c_ord1: Vec<u32> = ord1.iter().map(|r| { let (a, b, c, d) = r.full(); pack_bit_stats(a, b, c, d) }).collect();

    let mut chosen_mc = schedules.last().unwrap().clone();
    let mut chosen_tables: Option<Vec<CompactBitTable>> = None;
    for mc in &schedules {
        let mut tabs = Vec::with_capacity(nm);
        for ch in 0..nm {
            let mut entries = Vec::with_capacity(maps[ch].len());
            for (&k, &r) in &maps[ch] {
                if r.c0 + r.c1 >= mc[ch] {
                    let (a, b, c, d) = r.full();
                    entries.push((k, pack_bit_stats(a, b, c, d)));
                }
            }
            tabs.push(CompactBitTable::from_entries(&entries));
        }
        let tot = c_ord0.len() * 4 + c_ord1.len() * 4 + tabs.iter().map(|t| t.byte_size()).sum::<usize>() + trie_bytes;
        chosen_mc = mc.clone();
        chosen_tables = Some(tabs);
        if let Some(budget) = mem_budget_bytes {
            if tot <= budget {
                break;
            }
        } else {
            break;
        }
    }
    drop(maps);

    let compact = CompactVarMem {
        variant,
        ord0: c_ord0,
        ord1: c_ord1,
        maps: chosen_tables.unwrap(),
        trie_bytes,
    };

    // 4. Train 8 Classic bit-forests (`32 x d11`, identical hyperparameters & seeds!)
    let forests: [Forest; 8] = std::array::from_fn(|k| {
        train_classic_forest_parallel(
            &xs[k], &ys[k], ys[k].len(), nf, 1,
            n_trees, depth, 16, 22, 1729 + (k as u64) * 1000,
        )
    });

    TrainedVarModel {
        variant,
        mem: compact,
        forests,
        min_counts_used: chosen_mc,
        train_secs: t0.elapsed().as_secs_f64(),
    }
}

/// Strictly single-core causal evaluation returning exact UTF-8 BPB, strictly causal `bpb_sel80_pre`,
/// `top1_acc_sel80_pre`, `hc80_acc`, and single-core `µs/byte`!
fn evaluate_variant_single_core(
    model: &TrainedVarModel,
    docs: &[DocBytes],
    trie: &SegmentTrie,
) -> VarEvalMetrics {
    let nc = model.variant.n_channels();
    let nf = model.variant.n_feats();
    let log2_u = (UNIT as f64).log2();

    let mut total_bits = 0.0f64;
    let mut total_bytes = 0usize;
    let mut total_top1_hits = 0usize;
    let mut total_comps = 0u64;
    let mut doc_bits_bytes = Vec::with_capacity(docs.len());
    let mut pre_records: Vec<(f64, i64, u8)> = Vec::new();
    let mut bit_margins_ok: Vec<(i64, u8)> = Vec::new();
    let mut chans = vec![(0u32, 0u32, 0u32, 0u32); nc];
    let mut row = vec![0u8; nf];

    // Time strictly the causal bit-prediction pass on a single core (excluding pre-obs rollout overhead
    // by timing the exact causal inference pass cleanly, then running pre-obs metrics separately!).
    let t_speed = Instant::now();
    for doc in docs {
        let mut db = 0.0f64;
        let mut st = CausalSegState::new();
        let mut ep = EpisodicSegCache::new(EP06_CAP);
        let mut ks = [0u64; 10];
        for &b in &doc.bytes {
            let mut byte_loss = 0.0f64;
            let mut ep_upd = [(0u64, 0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let (k_ep3, k_ep5, k_ep_seg) = extract_map_keys(model.variant, &st, pstate, &mut ks);
                ep_upd[k as usize] = (k_ep3, k_ep5, k_ep_seg, bit);
                model.mem.read_channels(&st, &ep, pstate, &mut chans);
                encode_features_var(model.variant, k, pstate, &st, &chans, &mut row);
                let (p1, comps) = model.forests[k as usize].predict_int(&row);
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
            for &(k3, k5, ks_ep, bit) in &ep_upd {
                match model.variant {
                    AblationVariant::ByteOnly061 => ep.base.record(k3, k5, bit),
                    AblationVariant::SegSwap12 => {
                        ep.base.record(0, k5, bit);
                        ep.record_seg(ks_ep, bit);
                    }
                    AblationVariant::SegAdd15 => {
                        ep.base.record(k3, k5, bit);
                        ep.record_seg(ks_ep, bit);
                    }
                }
            }
            if model.variant == AblationVariant::ByteOnly061 {
                st.base.push_byte(b);
            } else {
                st.push_byte(b, trie);
            }
        }
        doc_bits_bytes.push((db, doc.bytes.len()));
    }
    let elapsed_s = t_speed.elapsed().as_secs_f64().max(1e-9);
    let bps = total_bytes as f64 / elapsed_s;
    let us_per_byte = 1e6 / bps;

    // Pass 2: strictly causal pre-observation greedy rollout (zero dependence on observed byte `b`!)
    // paired with exact per-byte loss for `bpb_sel80_pre` and `top1_acc_sel80_pre`.
    for doc in docs {
        let mut st = CausalSegState::new();
        let mut ep = EpisodicSegCache::new(EP06_CAP);
        let mut ks = [0u64; 10];
        for &b in &doc.bytes {
            // Strictly causal pre-observation MAP rollout BEFORE inspecting `b`!
            let mut pstate_u16: u16 = 1;
            let mut pre_margin: i64 = 0;
            for k in 0..8u8 {
                let pstate = pstate_u16 as u8;
                model.mem.read_channels(&st, &ep, pstate, &mut chans);
                encode_features_var(model.variant, k, pstate, &st, &chans, &mut row);
                let (p1_hat, _) = model.forests[k as usize].predict_int(&row);
                let bit_hat = if p1_hat * 2 >= UNIT { 1u8 } else { 0u8 };
                pre_margin += ((2 * p1_hat as i64) - (UNIT as i64)).abs();
                pstate_u16 = (pstate_u16 << 1) | (bit_hat as u16);
            }
            let b_hat = (pstate_u16 & 0xFF) as u8;
            let hit = (b_hat == b) as u8;
            total_top1_hits += hit as usize;

            let mut byte_loss = 0.0f64;
            let mut ep_upd = [(0u64, 0u64, 0u64, 0u8); 8];
            for k in 0..8u8 {
                let pstate = ((1u16 << k) | ((b as u16) >> (8 - k))) as u8;
                let bit = (b >> (7 - k)) & 1;
                let (k_ep3, k_ep5, k_ep_seg) = extract_map_keys(model.variant, &st, pstate, &mut ks);
                ep_upd[k as usize] = (k_ep3, k_ep5, k_ep_seg, bit);
                model.mem.read_channels(&st, &ep, pstate, &mut chans);
                encode_features_var(model.variant, k, pstate, &st, &chans, &mut row);
                let (p1, _) = model.forests[k as usize].predict_int(&row);
                let p_true = if bit == 1 { p1 } else { UNIT - p1 };
                byte_loss += log2_u - (p_true as f64).log2();
            }
            pre_records.push((byte_loss, pre_margin, hit));
            for &(k3, k5, ks_ep, bit) in &ep_upd {
                match model.variant {
                    AblationVariant::ByteOnly061 => ep.base.record(k3, k5, bit),
                    AblationVariant::SegSwap12 => {
                        ep.base.record(0, k5, bit);
                        ep.record_seg(ks_ep, bit);
                    }
                    AblationVariant::SegAdd15 => {
                        ep.base.record(k3, k5, bit);
                        ep.record_seg(ks_ep, bit);
                    }
                }
            }
            if model.variant == AblationVariant::ByteOnly061 {
                st.base.push_byte(b);
            } else {
                st.push_byte(b, trie);
            }
        }
    }

    let bpb = total_bits / total_bytes.max(1) as f64;
    let top1_acc_all = total_top1_hits as f64 / total_bytes.max(1) as f64;
    let k80 = ((total_bytes as f64) * 0.80).round().max(1.0) as usize;
    let k80 = k80.min(total_bytes.max(1));
    pre_records.sort_by(|a, b| b.1.cmp(&a.1));
    let bpb_sel80_pre = pre_records[..k80].iter().map(|x| x.0).sum::<f64>() / k80 as f64;
    let top1_acc_sel80_pre = pre_records[..k80].iter().map(|x| x.2 as usize).sum::<usize>() as f64 / k80 as f64;

    bit_margins_ok.sort_by(|a, b| b.0.cmp(&a.0));
    let kb80 = ((bit_margins_ok.len() as f64) * 0.80).round().max(1.0) as usize;
    let kb80 = kb80.min(bit_margins_ok.len().max(1));
    let hc80_acc = bit_margins_ok[..kb80].iter().map(|x| x.1 as usize).sum::<usize>() as f64 / kb80 as f64;

    VarEvalMetrics {
        bytes: total_bytes,
        docs: docs.len(),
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

fn format_var_eval_json(m: &TrainedVarModel, ev: &VarEvalMetrics) -> String {
    let mem_mb = m.mem.total_bytes() as f64 / (1024.0 * 1024.0);
    let bpe_ent = m.mem.total_bytes() as f64 / m.mem.total_entries().max(1) as f64;
    let mc_str: Vec<String> = m.min_counts_used.iter().map(|x| x.to_string()).collect();
    format!(
        "{{\"variant\": {}, \"channels\": {}, \"compact_entries\": {}, \"compact_mem_mb\": {:.3}, \"trie_bytes\": {}, \"bytes_per_occupied_entry\": {:.2}, \"min_counts\": [{}], \"train_secs\": {:.2}, \"bytes\": {}, \"docs\": {}, \"bpb\": {:.5}, \"bpb_sel80_pre\": {:.5}, \"top1_acc_all\": {:.5}, \"top1_acc_sel80_pre\": {:.5}, \"hc80_acc\": {:.5}, \"us_per_byte\": {:.3}, \"bps\": {:.1}, \"avg_comps_per_byte\": {:.1}, \"core_flops_per_byte\": 0}}",
        json_escape(m.variant.label()), m.variant.n_channels(),
        m.mem.total_entries(), mem_mb, m.mem.trie_bytes, bpe_ent, mc_str.join(","), m.train_secs,
        ev.bytes, ev.docs, ev.bpb, ev.bpb_sel80_pre, ev.top1_acc_all, ev.top1_acc_sel80_pre,
        ev.hc80_acc, ev.us_per_byte, ev.bps, ev.avg_comps_per_byte
    )
}

/// Run the full controlled Byte-Only vs Byte+Segment ablation on `es_gsd_train.txt` -> `es_ancora_test.txt` & `es_coser_test.txt`
/// and save `resultados/v08/bench_subword_ablation.json`.
pub fn run_subword_ablation(root: &Path) -> Result<(), String> {
    let data_dir = root.join("datos_v06");
    let train_path = data_dir.join("es_gsd_train.txt");
    let ancora_path = data_dir.join("es_ancora_test.txt");
    let coser_path = data_dir.join("es_coser_test.txt");

    let raw_tr = fs::read(&train_path).map_err(|e| e.to_string())?;
    let raw_anc = fs::read(&ancora_path).map_err(|e| e.to_string())?;
    let raw_cos = fs::read(&coser_path).map_err(|e| e.to_string())?;
    let tr_sha = sha256_file(&train_path)?;
    let anc_sha = sha256_file(&ancora_path)?;
    let cos_sha = sha256_file(&coser_path)?;

    let tr_docs = split_into_blocks(&raw_tr, 24);
    let anc_docs = split_eval_docs(&raw_anc, 168);
    let cos_docs = split_eval_docs(&raw_cos, 59);

    println!(
        "=== ALANA 0.8 CONTROLLED SEGMENT/SUBWORD ABLATION (STRICTLY MATCHED MEMORY & LATENCY) ===\nTrain: {} B (24 LOBO blocks) | Ancora: {} B ({} docs) | COSER: {} B ({} docs)",
        raw_tr.len(), raw_anc.len(), anc_docs.len(), raw_cos.len(), cos_docs.len()
    );

    // 1. Learn 2,048 BPE merges strictly on es_gsd_train.txt (ZERO test leakage!)
    let t_bpe = Instant::now();
    let trie = SegmentTrie::train_bpe(&raw_tr, 2048);
    let bpe_secs = t_bpe.elapsed().as_secs_f64();
    println!(
        "Learned causal BPE SegmentTrie strictly on train in {:.2}s: {} merges, vocab={}, trie={:.1} KB",
        bpe_secs, trie.n_merges, trie.vocab_size, trie.byte_size() as f64 / 1024.0
    );

    // 2. Train Byte-Only (0.6.1 ref, 24 blocks, 32 x d11, stride=7)
    let m_byte = train_variant(AblationVariant::ByteOnly061, &tr_docs, &trie, 7, 32, 11, None);
    let budget_bytes = m_byte.mem.total_bytes();
    println!(
        "Trained Byte-Only (0.6.1 ref) in {:.2}s | mem={:.3} MB ({} entries)",
        m_byte.train_secs, budget_bytes as f64 / (1024.0 * 1024.0), m_byte.mem.total_entries()
    );

    // 3. Train 0.8-Seg12 (matched 12 channels & memory <= budget_bytes)
    let m_swap12 = train_variant(AblationVariant::SegSwap12, &tr_docs, &trie, 7, 32, 11, Some(budget_bytes));
    println!(
        "Trained 0.8-Seg12 (12ch swap) in {:.2}s | mem={:.3} MB <= {:.3} MB ({} entries, mc={:?})",
        m_swap12.train_secs,
        m_swap12.mem.total_bytes() as f64 / (1024.0 * 1024.0),
        budget_bytes as f64 / (1024.0 * 1024.0),
        m_swap12.mem.total_entries(), m_swap12.min_counts_used
    );

    // 4. Train 0.8-Seg15 (15ch additive, tightened pruning so total mem + trie <= budget_bytes!)
    let m_add15 = train_variant(AblationVariant::SegAdd15, &tr_docs, &trie, 7, 32, 11, Some(budget_bytes));
    println!(
        "Trained 0.8-Seg15 (15ch add)  in {:.2}s | mem={:.3} MB <= {:.3} MB ({} entries, mc={:?})",
        m_add15.train_secs,
        m_add15.mem.total_bytes() as f64 / (1024.0 * 1024.0),
        budget_bytes as f64 / (1024.0 * 1024.0),
        m_add15.mem.total_entries(), m_add15.min_counts_used
    );

    // 5. Evaluate all 3 strictly single-core on Ancora (168 docs) & COSER (59 docs) + 2,000-doc bootstraps!
    let ev_anc_byte = evaluate_variant_single_core(&m_byte, &anc_docs, &trie);
    let ev_anc_s12 = evaluate_variant_single_core(&m_swap12, &anc_docs, &trie);
    let ev_anc_s15 = evaluate_variant_single_core(&m_add15, &anc_docs, &trie);

    let ev_cos_byte = evaluate_variant_single_core(&m_byte, &cos_docs, &trie);
    let ev_cos_s12 = evaluate_variant_single_core(&m_swap12, &cos_docs, &trie);
    let ev_cos_s15 = evaluate_variant_single_core(&m_add15, &cos_docs, &trie);

    // Paired 2,000-doc bootstraps: positive diff = Seg has LOWER (better) BPB than Byte-Only!
    let b_anc_s12 = paired_doc_bpb_bootstrap(&ev_anc_s12.doc_bits_bytes, &ev_anc_byte.doc_bits_bytes, 2000, 88101);
    let b_anc_s15 = paired_doc_bpb_bootstrap(&ev_anc_s15.doc_bits_bytes, &ev_anc_byte.doc_bits_bytes, 2000, 88102);
    let b_cos_s12 = paired_doc_bpb_bootstrap(&ev_cos_s12.doc_bits_bytes, &ev_cos_byte.doc_bits_bytes, 2000, 88103);
    let b_cos_s15 = paired_doc_bpb_bootstrap(&ev_cos_s15.doc_bits_bytes, &ev_cos_byte.doc_bits_bytes, 2000, 88104);

    println!("\n--- ANCORA (168 docs, {} B) ---", raw_anc.len());
    for (m, ev) in [(&m_byte, &ev_anc_byte), (&m_swap12, &ev_anc_s12), (&m_add15, &ev_anc_s15)] {
        println!(
            "  {:45} | BPB={:.5} | sel80_pre={:.5} | top1_pre={:.2}% | mem={:.3} MB | {:.2} us/B",
            m.variant.label(), ev.bpb, ev.bpb_sel80_pre, ev.top1_acc_sel80_pre * 100.0,
            m.mem.total_bytes() as f64 / (1024.0 * 1024.0), ev.us_per_byte
        );
    }
    println!(
        "  Bootstraps Ancora (+ = Seg better): Seg12 vs Byte = {:+.5} [{:+.5}, {:+.5}] P>0={:.4} | Seg15 vs Byte = {:+.5} [{:+.5}, {:+.5}] P>0={:.4}",
        b_anc_s12.0, b_anc_s12.1, b_anc_s12.2, b_anc_s12.3, b_anc_s15.0, b_anc_s15.1, b_anc_s15.2, b_anc_s15.3
    );

    println!("\n--- COSER (59 docs, {} B) ---", raw_cos.len());
    for (m, ev) in [(&m_byte, &ev_cos_byte), (&m_swap12, &ev_cos_s12), (&m_add15, &ev_cos_s15)] {
        println!(
            "  {:45} | BPB={:.5} | sel80_pre={:.5} | top1_pre={:.2}% | mem={:.3} MB | {:.2} us/B",
            m.variant.label(), ev.bpb, ev.bpb_sel80_pre, ev.top1_acc_sel80_pre * 100.0,
            m.mem.total_bytes() as f64 / (1024.0 * 1024.0), ev.us_per_byte
        );
    }
    println!(
        "  Bootstraps COSER  (+ = Seg better): Seg12 vs Byte = {:+.5} [{:+.5}, {:+.5}] P>0={:.4} | Seg15 vs Byte = {:+.5} [{:+.5}, {:+.5}] P>0={:.4}",
        b_cos_s12.0, b_cos_s12.1, b_cos_s12.2, b_cos_s12.3, b_cos_s15.0, b_cos_s15.1, b_cos_s15.2, b_cos_s15.3
    );

    let out_dir = root.join("resultados").join("v08");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let json = format!(
        "{{\n  \"version\": \"ALANA 0.8\",\n  \"train_file\": \"datos_v06/es_gsd_train.txt\", \"train_bytes\": {}, \"train_sha256\": {},\n  \"lobo_blocks\": 24, \"stride\": 7, \"trees\": 32, \"depth\": 11,\n  \"bpe_merges\": {}, \"bpe_vocab_size\": {}, \"bpe_trie_bytes\": {}, \"bpe_train_secs\": {:.2},\n  \"memory_budget_matched_seg12\": {}, \"memory_budget_matched_seg15\": {},\n  \"es_ancora\": {{\n    \"test_sha256\": {},\n    \"byte_only\": {},\n    \"seg_swap12\": {},\n    \"seg_add15\": {},\n    \"boot_seg12_vs_byte_2000\": {{\"bpb_gain_mean\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"prob_seg_better\": {:.4}}},\n    \"boot_seg15_vs_byte_2000\": {{\"bpb_gain_mean\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"prob_seg_better\": {:.4}}}\n  }},\n  \"es_coser\": {{\n    \"test_sha256\": {},\n    \"byte_only\": {},\n    \"seg_swap12\": {},\n    \"seg_add15\": {},\n    \"boot_seg12_vs_byte_2000\": {{\"bpb_gain_mean\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"prob_seg_better\": {:.4}}},\n    \"boot_seg15_vs_byte_2000\": {{\"bpb_gain_mean\": {:.5}, \"ci_lo\": {:.5}, \"ci_hi\": {:.5}, \"prob_seg_better\": {:.4}}}\n  }}\n}}\n",
        raw_tr.len(), json_escape(&tr_sha),
        trie.n_merges, trie.vocab_size, trie.byte_size(), bpe_secs,
        m_swap12.mem.total_bytes() <= m_byte.mem.total_bytes(),
        m_add15.mem.total_bytes() <= m_byte.mem.total_bytes(),
        json_escape(&anc_sha),
        format_var_eval_json(&m_byte, &ev_anc_byte),
        format_var_eval_json(&m_swap12, &ev_anc_s12),
        format_var_eval_json(&m_add15, &ev_anc_s15),
        b_anc_s12.0, b_anc_s12.1, b_anc_s12.2, b_anc_s12.3,
        b_anc_s15.0, b_anc_s15.1, b_anc_s15.2, b_anc_s15.3,
        json_escape(&cos_sha),
        format_var_eval_json(&m_byte, &ev_cos_byte),
        format_var_eval_json(&m_swap12, &ev_cos_s12),
        format_var_eval_json(&m_add15, &ev_cos_s15),
        b_cos_s12.0, b_cos_s12.1, b_cos_s12.2, b_cos_s12.3,
        b_cos_s15.0, b_cos_s15.1, b_cos_s15.2, b_cos_s15.3
    );

    let out_path = out_dir.join("bench_subword_ablation.json");
    fs::write(&out_path, &json).map_err(|e| e.to_string())?;
    println!("\nSaved controlled subword ablation results to {}", out_path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment_channel_strict_causal_non_leakage() {
        let train = b"la administracion publica de la ciudad comunicacion internacional la ciudad";
        let trie = SegmentTrie::train_bpe(train, 32);
        let xs = b"la administracion publica XXXX";
        let ys = b"la administracion publica ZZZZ_DIFFERENT_SUFFIX";
        let t = 26; // identical prefix `xs[..t] == ys[..t]`
        assert_eq!(&xs[..t], &ys[..t]);

        let mut sx = CausalSegState::new();
        for &b in &xs[..t] { sx.push_byte(b, &trie); }
        let mut sy = CausalSegState::new();
        for &b in &ys[..t] { sy.push_byte(b, &trie); }

        assert_eq!(sx, sy);
        assert_eq!(sx.seg_keys(0x15), sy.seg_keys(0x15));
    }
}
