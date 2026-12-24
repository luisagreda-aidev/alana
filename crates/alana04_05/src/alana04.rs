//! ALANA 0.4: Native Rust multiscale recurrent + episodic LOBO memory,
//! weightless discrete trust circuits (classic & branchless oblivious),
//! native matched-topology Averaged Perceptron, and independent LOBO oracle.
use crate::circuits::{ClassicTree, ObliviousTree};
use crate::corpus::Sample04;
use crate::hash_sha::{hash_key_128, FastMap, Rng64};

/// UTF-8 safe suffix of `k` characters (returns None if char length < k).
#[inline]
fn suffix_chars(s: &str, k: usize) -> Option<&str> {
    let mut iter = s.char_indices().rev();
    let mut start = 0;
    for _ in 0..k {
        match iter.next() {
            Some((idx, _)) => start = idx,
            None => return None,
        }
    }
    Some(&s[start..])
}

#[inline]
fn prefix_chars(s: &str, k: usize) -> Option<&str> {
    let mut iter = s.char_indices();
    let mut end = s.len();
    for step in 0..k {
        match iter.next() {
            Some(_) => {}
            None => return None,
        }
        if step + 1 == k {
            end = iter.next().map(|(idx, _)| idx).unwrap_or(s.len());
        }
    }
    Some(&s[..end])
}

/// 16 base ALANA 0.3 schemas + 8 targeted multiscale agreement/phrasal/recurrent schemas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schema04 {
    // 16 schemas from ALANA 0.3 (strictly local 3-word window)
    PalWord,
    PalSuf5,
    PalSuf4,
    PalSuf3,
    PalSuf2,
    PalSuf1,
    IzqPalSuf3,
    IzqPalSuf2,
    IzqPalSuf1,
    PalSuf3DerSuf3,
    PalSuf2DerSuf2,
    PalSuf1DerSuf1,
    DerSuf4,
    DerPref1DerSuf1,
    DerSuf3,
    IzqSuf2DerSuf2,
    // 8 NEW targeted multiscale / phrasal / O(L) recurrent agreement schemas
    DerSuf2,               // universal Spanish verbal/adj ending (-an, -en, -os, -as, -es)
    Prev1WordDer1Suf2,     // relative/clause binder + verb ending ("que ... -an"!)
    PalWordDer2Word,       // phrasal span over preposition ("cabeza ... familia", "orden ... día")
    PalSuf2Der2Suf2,       // N1 ending + N2 ending across preposition ("N1 de N2")
    Der1WordDer2Suf2,      // preposition + N2 ending ("de ... -ia/-os/-as")
    NextAgreeRightSuf2,    // O(L) backward register: nearest right verb/adj suffix-2 up to +10 tokens
    NextAgreeRightSuf3,    // O(L) backward register: nearest right verb/adj suffix-3 up to +10 tokens
    PalSuf1NextAgreeSuf2,  // noun ending + distant right verb/adj ending (long-range concord!)
}

pub const TOPOLOGY_03: [Schema04; 16] = [
    Schema04::PalWord,
    Schema04::PalSuf5,
    Schema04::PalSuf4,
    Schema04::PalSuf3,
    Schema04::PalSuf2,
    Schema04::PalSuf1,
    Schema04::IzqPalSuf3,
    Schema04::IzqPalSuf2,
    Schema04::IzqPalSuf1,
    Schema04::PalSuf3DerSuf3,
    Schema04::PalSuf2DerSuf2,
    Schema04::PalSuf1DerSuf1,
    Schema04::DerSuf4,
    Schema04::DerPref1DerSuf1,
    Schema04::DerSuf3,
    Schema04::IzqSuf2DerSuf2,
];

pub const MULTISCALE_CANDIDATES: [Schema04; 8] = [
    Schema04::DerSuf2,
    Schema04::Prev1WordDer1Suf2,
    Schema04::PalWordDer2Word,
    Schema04::PalSuf2Der2Suf2,
    Schema04::Der1WordDer2Suf2,
    Schema04::NextAgreeRightSuf2,
    Schema04::NextAgreeRightSuf3,
    Schema04::PalSuf1NextAgreeSuf2,
];

pub const TOPOLOGY_04: [Schema04; 24] = [
    Schema04::PalWord,
    Schema04::PalSuf5,
    Schema04::PalSuf4,
    Schema04::PalSuf3,
    Schema04::PalSuf2,
    Schema04::PalSuf1,
    Schema04::IzqPalSuf3,
    Schema04::IzqPalSuf2,
    Schema04::IzqPalSuf1,
    Schema04::PalSuf3DerSuf3,
    Schema04::PalSuf2DerSuf2,
    Schema04::PalSuf1DerSuf1,
    Schema04::DerSuf4,
    Schema04::DerPref1DerSuf1,
    Schema04::DerSuf3,
    Schema04::IzqSuf2DerSuf2,
    Schema04::DerSuf2,
    Schema04::Prev1WordDer1Suf2,
    Schema04::PalWordDer2Word,
    Schema04::PalSuf2Der2Suf2,
    Schema04::Der1WordDer2Suf2,
    Schema04::NextAgreeRightSuf2,
    Schema04::NextAgreeRightSuf3,
    Schema04::PalSuf1NextAgreeSuf2,
];

pub fn schema_label(s: Schema04) -> &'static str {
    match s {
        Schema04::PalWord => "pal.pal",
        Schema04::PalSuf5 => "pal.suf5",
        Schema04::PalSuf4 => "pal.suf4",
        Schema04::PalSuf3 => "pal.suf3",
        Schema04::PalSuf2 => "pal.suf2",
        Schema04::PalSuf1 => "pal.suf1",
        Schema04::IzqPalSuf3 => "izq.pal+pal.suf3",
        Schema04::IzqPalSuf2 => "izq.pal+pal.suf2",
        Schema04::IzqPalSuf1 => "izq.pal+pal.suf1",
        Schema04::PalSuf3DerSuf3 => "pal.suf3+der.suf3",
        Schema04::PalSuf2DerSuf2 => "pal.suf2+der.suf2",
        Schema04::PalSuf1DerSuf1 => "pal.suf1+der.suf1",
        Schema04::DerSuf4 => "der.suf4",
        Schema04::DerPref1DerSuf1 => "der.pref1+der.suf1",
        Schema04::DerSuf3 => "der.suf3",
        Schema04::IzqSuf2DerSuf2 => "izq.suf2+der.suf2",
        Schema04::DerSuf2 => "der.suf2",
        Schema04::Prev1WordDer1Suf2 => "izq.pal+der.suf2",
        Schema04::PalWordDer2Word => "pal.pal+der2.pal",
        Schema04::PalSuf2Der2Suf2 => "pal.suf2+der2.suf2",
        Schema04::Der1WordDer2Suf2 => "der.pal+der2.suf2",
        Schema04::NextAgreeRightSuf2 => "claus.der_conc.suf2",
        Schema04::NextAgreeRightSuf3 => "claus.der_conc.suf3",
        Schema04::PalSuf1NextAgreeSuf2 => "pal.suf1+claus.der_conc.suf2",
    }
}

#[inline]
pub fn eval_schema04(s: Schema04, x: &Sample04) -> Option<u128> {
    let tag = s as u32 + 1;
    match s {
        Schema04::PalWord => Some(hash_key_128(tag, x.word.as_bytes(), b"")),
        Schema04::PalSuf5 => suffix_chars(&x.word, 5).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::PalSuf4 => suffix_chars(&x.word, 4).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::PalSuf3 => suffix_chars(&x.word, 3).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::PalSuf2 => suffix_chars(&x.word, 2).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::PalSuf1 => suffix_chars(&x.word, 1).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::IzqPalSuf3 => suffix_chars(&x.word, 3).map(|v| hash_key_128(tag, x.prev1.as_bytes(), v.as_bytes())),
        Schema04::IzqPalSuf2 => suffix_chars(&x.word, 2).map(|v| hash_key_128(tag, x.prev1.as_bytes(), v.as_bytes())),
        Schema04::IzqPalSuf1 => suffix_chars(&x.word, 1).map(|v| hash_key_128(tag, x.prev1.as_bytes(), v.as_bytes())),
        Schema04::PalSuf3DerSuf3 => match (suffix_chars(&x.word, 3), suffix_chars(&x.nxt1, 3)) {
            (Some(a), Some(b)) => Some(hash_key_128(tag, a.as_bytes(), b.as_bytes())),
            _ => None,
        },
        Schema04::PalSuf2DerSuf2 => match (suffix_chars(&x.word, 2), suffix_chars(&x.nxt1, 2)) {
            (Some(a), Some(b)) => Some(hash_key_128(tag, a.as_bytes(), b.as_bytes())),
            _ => None,
        },
        Schema04::PalSuf1DerSuf1 => match (suffix_chars(&x.word, 1), suffix_chars(&x.nxt1, 1)) {
            (Some(a), Some(b)) => Some(hash_key_128(tag, a.as_bytes(), b.as_bytes())),
            _ => None,
        },
        Schema04::DerSuf4 => suffix_chars(&x.nxt1, 4).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::DerPref1DerSuf1 => match (prefix_chars(&x.nxt1, 1), suffix_chars(&x.nxt1, 1)) {
            (Some(a), Some(b)) => Some(hash_key_128(tag, a.as_bytes(), b.as_bytes())),
            _ => None,
        },
        Schema04::DerSuf3 => suffix_chars(&x.nxt1, 3).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::IzqSuf2DerSuf2 => match (suffix_chars(&x.prev1, 2), suffix_chars(&x.nxt1, 2)) {
            (Some(a), Some(b)) => Some(hash_key_128(tag, a.as_bytes(), b.as_bytes())),
            _ => None,
        },
        // Targeted multiscale / phrasal / recurrent agreement schemas
        Schema04::DerSuf2 => suffix_chars(&x.nxt1, 2).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::Prev1WordDer1Suf2 => suffix_chars(&x.nxt1, 2).map(|v| hash_key_128(tag, x.prev1.as_bytes(), v.as_bytes())),
        Schema04::PalWordDer2Word => Some(hash_key_128(tag, x.word.as_bytes(), x.nxt2.as_bytes())),
        Schema04::PalSuf2Der2Suf2 => match (suffix_chars(&x.word, 2), suffix_chars(&x.nxt2, 2)) {
            (Some(a), Some(b)) => Some(hash_key_128(tag, a.as_bytes(), b.as_bytes())),
            _ => None,
        },
        Schema04::Der1WordDer2Suf2 => suffix_chars(&x.nxt2, 2).map(|v| hash_key_128(tag, x.nxt1.as_bytes(), v.as_bytes())),
        Schema04::NextAgreeRightSuf2 => suffix_chars(&x.next_agree_right, 2).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::NextAgreeRightSuf3 => suffix_chars(&x.next_agree_right, 3).map(|v| hash_key_128(tag, v.as_bytes(), b"")),
        Schema04::PalSuf1NextAgreeSuf2 => match (suffix_chars(&x.word, 1), suffix_chars(&x.next_agree_right, 2)) {
            (Some(a), Some(b)) => Some(hash_key_128(tag, a.as_bytes(), b.as_bytes())),
            _ => None,
        },
    }
}

/// Native Rust LOBO Memory over dynamic schema slice (128-bit collision-free keys).
pub struct Memory04 {
    pub topology: Vec<Schema04>,
    pub table: FastMap<u128, [u32; 8]>,
    pub parts: Option<FastMap<(u128, usize), [u32; 4]>>,
}

impl Memory04 {
    pub fn new(topology: &[Schema04]) -> Self {
        Self {
            topology: topology.to_vec(),
            table: FastMap::default(),
            parts: Some(FastMap::default()),
        }
    }

    pub fn learn(&mut self, x: &Sample04) {
        let parts = self.parts.as_mut().expect("Frozen memory snapshot");
        let lbl = x.label as usize;
        let src = x.doc_id;
        for &s in &self.topology {
            if let Some(key) = eval_schema04(s, x) {
                let t = self.table.entry(key).or_insert([0u32; 8]);
                let d = parts.entry((key, src)).or_insert([0u32; 4]);
                t[lbl] += 1;
                if d[lbl] == 0 {
                    t[4 + lbl] += 1;
                }
                d[lbl] += 1;
            }
        }
    }

    pub fn freeze(&mut self) {
        self.parts = None;
    }

    #[inline]
    pub fn read_into(&self, x: &Sample04, omit: Option<usize>, out: &mut [[u32; 8]]) {
        let parts = self.parts.as_ref();
        for (slot_i, &s) in self.topology.iter().enumerate() {
            if let Some(key) = eval_schema04(s, x) {
                let mut rec = self.table.get(&key).copied().unwrap_or([0u32; 8]);
                if let Some(g) = omit {
                    let p = parts.expect("Frozen memory has no block parts");
                    if let Some(d) = p.get(&(key, g)) {
                        for c in 0..4 {
                            rec[c] -= d[c];
                            if d[c] > 0 {
                                rec[4 + c] -= 1;
                            }
                        }
                    }
                }
                out[slot_i] = rec;
            } else {
                out[slot_i] = [0u32; 8];
            }
        }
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

/// Write 8 integer stats for a single 8-u32 record into 4 candidate rows simultaneously
/// using ONE 32-bit reciprocal multiplier per slot (zero 64-bit divisions!).
#[inline(always)]
fn write_slot_all_cands(rec: &[u32; 8], slot_offset: usize, n_feats: usize, rows_out: &mut [u8]) {
    let total = rec[0] + rec[1] + rec[2] + rec[3];
    if total == 0 {
        for cand in 0..4 {
            let dst = &mut rows_out[cand * n_feats + slot_offset..cand * n_feats + slot_offset + 8];
            dst.fill(0);
        }
        return;
    }
    let mut lead = 0u32;
    let mut second = 0u32;
    for &c in &rec[0..4] {
        if c >= lead {
            second = lead;
            lead = c;
        } else if c > second {
            second = c;
        }
    }
    let btot = bucket(total);
    // Exact fixed-point reciprocal for `100 * x / total` using single u64 multiply + shift!
    let inv_tot: u64 = ((100u64 << 32) / (total as u64)) + 1;
    for cand in 0..4 {
        let hits = rec[cand];
        let rival = if hits == lead { second } else { lead };
        let gen = hits + rec[cand ^ 2];
        let num = hits + rec[cand ^ 1];
        let f_hits = (((hits as u64) * inv_tot) >> 32).min(100) as u8;
        let f_gen = (((gen as u64) * inv_tot) >> 32).min(100) as u8;
        let f_num = (((num as u64) * inv_tot) >> 32).min(100) as u8;
        let adv = if hits >= rival {
            100u8 + ((((hits - rival) as u64) * inv_tot) >> 32).min(100) as u8
        } else {
            100u8 - ((((rival - hits) as u64) * inv_tot) >> 32).min(100) as u8
        };
        let dst = &mut rows_out[cand * n_feats + slot_offset..cand * n_feats + slot_offset + 8];
        dst[0] = btot;
        dst[1] = bucket(hits);
        dst[2] = bucket(rec[4 + cand]);
        dst[3] = f_hits;
        dst[4] = f_gen;
        dst[5] = f_num;
        dst[6] = adv;
        dst[7] = (hits == total) as u8;
    }
}

/// Fill 4 candidate rows (`4 * n_feats` bytes) directly from LOBO records + optional episodic cache.
#[inline]
pub fn extract_evidence_into(
    records: &[[u32; 8]],
    ep_counts: Option<[u32; 4]>,
    rows_out: &mut [u8],
) {
    let n_slots = records.len();
    let extra = if ep_counts.is_some() { 1 } else { 0 };
    let n_feats = 1 + 8 * (n_slots + extra);
    for cand in 0..4 {
        rows_out[cand * n_feats] = cand as u8;
    }
    for (si, rec) in records.iter().enumerate() {
        write_slot_all_cands(rec, 1 + 8 * si, n_feats, rows_out);
    }
    if let Some(c) = ep_counts {
        let er = [
            c[0], c[1], c[2], c[3],
            (c[0] > 0) as u32, (c[1] > 0) as u32, (c[2] > 0) as u32, (c[3] > 0) as u32,
        ];
        write_slot_all_cands(&er, 1 + 8 * n_slots, n_feats, rows_out);
    }
}

pub fn feature_names_04(topology: &[Schema04], use_episodic: bool) -> Vec<String> {
    const STATS: [&str; 8] = ["frecuencia", "apoyos", "bloques", "fracción", "género", "número", "ventaja", "unánime"];
    let mut names = vec!["artículo".to_string()];
    for &s in topology {
        for st in STATS {
            names.push(format!("{}.{}", schema_label(s), st));
        }
    }
    if use_episodic {
        for st in STATS {
            names.push(format!("doc.episodico.{}", st));
        }
    }
    names
}

pub enum ForestKind {
    Classic(Vec<ClassicTree>),
    Oblivious(Vec<ObliviousTree>),
}

pub struct Alana04Model {
    pub memory: Memory04,
    pub use_episodic: bool,
    pub forest: ForestKind,
    pub n_feats: usize,
}

impl Alana04Model {
    /// Pure integer, zero-float (`0 FLOPs`) inference returning `(pred, margin, scores)`.
    #[inline]
    pub fn infer_with_buf(
        &self,
        x: &Sample04,
        rec_buf: &mut [[u32; 8]],
        row_buf: &mut [u8],
    ) -> (u8, i64, [u64; 4]) {
        self.memory.read_into(x, None, rec_buf);
        let ep = if self.use_episodic { Some(x.ep_word_counts) } else { None };
        extract_evidence_into(rec_buf, ep, row_buf);
        let mut scores = [0u64; 4];
        match &self.forest {
            ForestKind::Classic(trees) => {
                let nt = trees.len() as u64;
                for c in 0..4 {
                    let row = &row_buf[c * self.n_feats..(c + 1) * self.n_feats];
                    let mut sum = 0u64;
                    for t in trees {
                        sum += t.fire(row);
                    }
                    scores[c] = sum / nt;
                }
            }
            ForestKind::Oblivious(trees) => {
                let nt = trees.len() as u64;
                for c in 0..4 {
                    let row = &row_buf[c * self.n_feats..(c + 1) * self.n_feats];
                    let mut sum = 0u64;
                    for t in trees {
                        sum += t.fire(row);
                    }
                    scores[c] = sum / nt;
                }
            }
        }
        let mut best_i = 0usize;
        let mut best_v = scores[0];
        let mut second_v = 0u64;
        for c in 1..4 {
            if scores[c] > best_v {
                second_v = best_v;
                best_v = scores[c];
                best_i = c;
            } else if scores[c] > second_v {
                second_v = scores[c];
            }
        }
        (best_i as u8, (best_v - second_v) as i64, scores)
    }

    #[allow(dead_code)]
    pub fn infer(&self, x: &Sample04) -> (u8, i64, [u64; 4]) {
        let mut rec_buf = vec![[0u32; 8]; self.memory.topology.len()];
        let mut row_buf = vec![0u8; 4 * self.n_feats];
        self.infer_with_buf(x, &mut rec_buf, &mut row_buf)
    }
}

/// Native Rust 5-epoch Averaged Perceptron equipped with EXACTLY the same multiscale + episodic features!
pub struct NativePerceptron04 {
    pub topology: Vec<Schema04>,
    pub use_episodic: bool,
    pub w: FastMap<u128, [i64; 4]>,
}

impl NativePerceptron04 {
    fn extract_keys(&self, x: &Sample04, out: &mut Vec<u128>) {
        out.clear();
        out.push(0); // bias
        for &s in &self.topology {
            if let Some(k) = eval_schema04(s, x) {
                out.push(k);
            }
        }
        if self.use_episodic {
            let tot: u32 = x.ep_word_counts.iter().sum();
            if tot > 0 {
                let mut best = 0usize;
                for c in 1..4 {
                    if x.ep_word_counts[c] > x.ep_word_counts[best] {
                        best = c;
                    }
                }
                out.push(hash_key_128(999, &[best as u8], &[]));
                if x.ep_word_counts[best] == tot {
                    out.push(hash_key_128(1000, &[best as u8], &[]));
                }
            }
        }
    }

    pub fn train(topology: &[Schema04], use_episodic: bool, rows: &[Sample04], epochs: usize) -> Self {
        let mut p = Self {
            topology: topology.to_vec(),
            use_episodic,
            w: FastMap::default(),
        };
        let mut cur_w: FastMap<u128, [i64; 4]> = FastMap::default();
        let mut agg_w: FastMap<u128, [i64; 4]> = FastMap::default();

        let mut samples: Vec<(Vec<u128>, usize)> = Vec::with_capacity(rows.len());
        let mut buf = Vec::with_capacity(topology.len() + 4);
        for r in rows {
            p.extract_keys(r, &mut buf);
            samples.push((buf.clone(), r.label as usize));
        }

        let mut rng = Rng64::new(1729);
        let mut remaining = (epochs * samples.len()) as i64;
        for _ in 0..epochs {
            rng.shuffle(&mut samples);
            for (ks, y) in &samples {
                let mut a = [0i64; 4];
                for &k in ks {
                    if let Some(wk) = cur_w.get(&k) {
                        a[0] += wk[0];
                        a[1] += wk[1];
                        a[2] += wk[2];
                        a[3] += wk[3];
                    }
                }
                let mut z = 0usize;
                for c in 1..4 {
                    if a[c] > a[z] {
                        z = c;
                    }
                }
                if z != *y {
                    for &k in ks {
                        let cw = cur_w.entry(k).or_insert([0; 4]);
                        cw[*y] += 1;
                        cw[z] -= 1;
                        let aw = agg_w.entry(k).or_insert([0; 4]);
                        aw[*y] += remaining;
                        aw[z] -= remaining;
                    }
                }
                remaining -= 1;
            }
        }
        p.w = agg_w;
        p
    }

    #[inline]
    pub fn infer_with_buf(&self, x: &Sample04, buf: &mut Vec<u128>) -> (u8, i64) {
        self.extract_keys(x, buf);
        let mut a = [0i64; 4];
        for &k in buf.iter() {
            if let Some(wk) = self.w.get(&k) {
                a[0] += wk[0];
                a[1] += wk[1];
                a[2] += wk[2];
                a[3] += wk[3];
            }
        }
        let mut z = 0usize;
        for c in 1..4 {
            if a[c] > a[z] {
                z = c;
            }
        }
        a.sort_unstable();
        (z as u8, a[3] - a[2])
    }
}

/// Independent LOBO oracle verifying 0 discrepancies across ALL 29 blocks and ALL 24 schemas!
pub fn verify_lobo_oracle_04(
    topology: &[Schema04],
    train: &[Sample04],
    eval_sets: &[(&str, &[Sample04])],
    n_blocks: usize,
) -> (usize, usize, usize) {
    let mut mem = Memory04::new(topology);
    for r in train {
        mem.learn(r);
    }
    let mut mismatches = 0usize;
    let mut exam_checks = 0usize;
    let mut slot_checks = 0usize;
    let mut rec_buf = vec![[0u32; 8]; topology.len()];

    for omit in std::iter::once(None).chain((0..n_blocks).map(Some)) {
        // Completely independent from-scratch rebuild using explicit source sets
        let mut ref_counts: FastMap<u128, [u32; 4]> = FastMap::default();
        let mut ref_blocks: FastMap<u128, [u64; 4]> = FastMap::default(); // 29 blocks fit in u64 bitmask!
        for r in train {
            if Some(r.doc_id) == omit {
                continue;
            }
            for &s in topology {
                if let Some(key) = eval_schema04(s, r) {
                    ref_counts.entry(key).or_insert([0; 4])[r.label as usize] += 1;
                    ref_blocks.entry(key).or_insert([0; 4])[r.label as usize] |= 1u64 << r.doc_id;
                }
            }
        }
        for &(_, rows) in eval_sets {
            for r in rows {
                mem.read_into(r, omit, &mut rec_buf);
                exam_checks += 1;
                for (si, &s) in topology.iter().enumerate() {
                    slot_checks += 1;
                    let expected = if let Some(key) = eval_schema04(s, r) {
                        if let Some(c) = ref_counts.get(&key) {
                            let bm = ref_blocks[&key];
                            [
                                c[0], c[1], c[2], c[3],
                                bm[0].count_ones(), bm[1].count_ones(), bm[2].count_ones(), bm[3].count_ones(),
                            ]
                        } else {
                            [0; 8]
                        }
                    } else {
                        [0; 8]
                    };
                    if rec_buf[si] != expected {
                        mismatches += 1;
                    }
                }
            }
        }
    }
    (exam_checks, slot_checks, mismatches)
}
