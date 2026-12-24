//! ALANA 0.4 Glass-Box Multiscale Article Restoration engine (wasm32 + native).
//! Supports binary serialization into .alana and live interactive restoration of user sentences with `_`!
use crate::circuits::Forest;
use crate::compact_table::CompactTable04;
use crate::hash_sha::{hash_key_128, json_escape, FastMap};

pub const ARTICLES: [&str; 4] = ["el", "la", "los", "las"];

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
        iter.next()?;
        if step + 1 == k {
            end = iter.next().map(|(idx, _)| idx).unwrap_or(s.len());
        }
    }
    Some(&s[..end])
}

pub fn article_index(w: &str) -> Option<u8> {
    match w {
        "el" => Some(0),
        "la" => Some(1),
        "los" => Some(2),
        "las" => Some(3),
        _ => None,
    }
}

pub fn is_agree_candidate(w: &str) -> bool {
    if !w.chars().all(|c| c.is_alphabetic()) {
        return false;
    }
    let chars = w.chars().count();
    if chars < 4 {
        return false;
    }
    w.ends_with("an")
        || w.ends_with("en")
        || w.ends_with("on")
        || w.ends_with("as")
        || w.ends_with("os")
        || w.ends_with("es")
        || w.ends_with("ía")
        || w.ends_with("ba")
        || w.ends_with("do")
        || w.ends_with("da")
        || chars >= 6
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schema04 {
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
    DerSuf2,
    Prev1WordDer1Suf2,
    PalWordDer2Word,
    PalSuf2Der2Suf2,
    Der1WordDer2Suf2,
    NextAgreeRightSuf2,
    NextAgreeRightSuf3,
    PalSuf1NextAgreeSuf2,
}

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

#[derive(Clone, Debug)]
pub struct Query04 {
    pub prev1: String,
    pub word: String,
    pub nxt1: String,
    pub nxt2: String,
    pub next_agree_right: String,
    pub ep_word_counts: [u32; 4],
}

#[inline]
pub fn eval_schema04(s: Schema04, x: &Query04) -> Option<u128> {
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
fn write_slot_all_cands(rec: &[u32; 8], slot_offset: usize, n_feats: usize, rows_out: &mut [u8]) {
    let total = rec[0] + rec[1] + rec[2] + rec[3];
    if total == 0 {
        for cand in 0..4 {
            rows_out[cand * n_feats + slot_offset..cand * n_feats + slot_offset + 8].fill(0);
        }
        return;
    }
    let (mut lead, mut second) = (0u32, 0u32);
    for &c in &rec[0..4] {
        if c >= lead {
            second = lead;
            lead = c;
        } else if c > second {
            second = c;
        }
    }
    let btot = bucket(total);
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

pub fn extract_evidence_04(records: &[[u32; 8]; 24], ep: [u32; 4], rows_out: &mut [u8]) {
    let n_feats = 1 + 8 * 25;
    for cand in 0..4 {
        rows_out[cand * n_feats] = cand as u8;
    }
    for (si, rec) in records.iter().enumerate() {
        write_slot_all_cands(rec, 1 + 8 * si, n_feats, rows_out);
    }
    let er = [
        ep[0], ep[1], ep[2], ep[3],
        (ep[0] > 0) as u32, (ep[1] > 0) as u32, (ep[2] > 0) as u32, (ep[3] > 0) as u32,
    ];
    write_slot_all_cands(&er, 1 + 8 * 24, n_feats, rows_out);
}

pub fn feature_names_04() -> Vec<String> {
    const STATS: [&str; 8] = ["frecuencia", "apoyos", "bloques", "fracción", "género", "número", "ventaja", "unánime"];
    let mut names = vec!["artículo".to_string()];
    for &s in &TOPOLOGY_04 {
        for st in STATS {
            names.push(format!("{}.{}", schema_label(s), st));
        }
    }
    for st in STATS {
        names.push(format!("doc.episodico.{}", st));
    }
    names
}

#[derive(Clone, Debug)]
pub struct FrozenAlana04 {
    pub table: CompactTable04,
    pub forest: Forest,
    pub abstain_margin: i64, // calibrated 85% coverage margin threshold on GSD dev!
}

impl FrozenAlana04 {
    pub fn write_bytes(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.abstain_margin.to_le_bytes());
        self.table.write_bytes(out);
        self.forest.write_bytes(out);
    }

    pub fn read_bytes(data: &[u8], pos: &mut usize) -> Result<Self, String> {
        if *pos + 8 > data.len() {
            return Err("EOF FrozenAlana04".into());
        }
        let abstain_margin = i64::from_le_bytes(data[*pos..*pos + 8].try_into().unwrap());
        *pos += 8;
        let table = CompactTable04::read_bytes(data, pos)?;
        let forest = Forest::read_bytes(data, pos)?;
        Ok(Self { table, forest, abstain_margin })
    }

    /// Tokenize raw user text (potentially multiple sentences) containing one or more `_` blanks,
    /// build causal episodic counts from earlier sentences + O(L) backward agreement registers,
    /// and return rich JSON traces for EVERY blank!
    pub fn restore_text_json(&self, text: &str, use_episodic: bool) -> String {
        let names = feature_names_04();
        let mut ep_map: FastMap<String, [u32; 4]> = FastMap::default();
        let mut blank_jsons = Vec::new();
        let mut row_buf = vec![0u8; 4 * (1 + 8 * 25)];

        // Split into rough sentences on newline / '.' / '?' / '!'
        for raw_sent in text.split(|c| c == '\n' || c == '.' || c == '!' || c == '?') {
            let tokens: Vec<String> = tokenize_spanish(raw_sent);
            if tokens.is_empty() {
                continue;
            }
            let n = tokens.len();
            // Backward O(L) agreement register
            let mut next_agree: Vec<String> = vec!["<eos>".to_string(); n];
            let mut nearest: Option<usize> = None;
            for i in (0..n).rev() {
                if i + 2 < n && is_agree_candidate(&tokens[i + 2]) {
                    nearest = Some(i + 2);
                }
                if let Some(j) = nearest {
                    if j >= i + 2 && j <= i + 10 {
                        next_agree[i] = tokens[j].clone();
                    } else if j > i + 10 {
                        nearest = None;
                    }
                }
            }

            let mut new_ep: Vec<(String, u8)> = Vec::new();
            for i in 0..n {
                if let Some(a) = article_index(&tokens[i]) {
                    if i + 1 < n && tokens[i + 1] != "_" {
                        new_ep.push((tokens[i + 1].clone(), a));
                    }
                } else if tokens[i] == "_" {
                    let prev1 = if i >= 1 { tokens[i - 1].clone() } else { "<bos>".into() };
                    let word = if i + 1 < n { tokens[i + 1].clone() } else { "<eos>".into() };
                    let nxt1 = if i + 2 < n { tokens[i + 2].clone() } else { "<eos>".into() };
                    let nxt2 = if i + 3 < n { tokens[i + 3].clone() } else { "<eos>".into() };
                    let ep = if use_episodic {
                        ep_map.get(&word).copied().unwrap_or([0; 4])
                    } else {
                        [0; 4]
                    };
                    let q = Query04 {
                        prev1: prev1.clone(),
                        word: word.clone(),
                        nxt1: nxt1.clone(),
                        nxt2: nxt2.clone(),
                        next_agree_right: next_agree[i].clone(),
                        ep_word_counts: ep,
                    };
                    let mut recs = [[0u32; 8]; 24];
                    for (si, &s) in TOPOLOGY_04.iter().enumerate() {
                        if let Some(k) = eval_schema04(s, &q) {
                            recs[si] = self.table.get(k);
                        }
                    }
                    extract_evidence_04(&recs, ep, &mut row_buf);
                    let n_feats = 1 + 8 * 25;
                    let mut scores = [0u64; 4];
                    let mut total_comps = 0usize;
                    for c in 0..4 {
                        let (sc, comps) = self.forest.predict_int(&row_buf[c * n_feats..(c + 1) * n_feats]);
                        scores[c] = sc;
                        total_comps += comps;
                    }
                    let mut best = 0usize;
                    let mut second_v = 0u64;
                    for c in 1..4 {
                        if scores[c] > scores[best] {
                            second_v = scores[best];
                            best = c;
                        } else if scores[c] > second_v {
                            second_v = scores[c];
                        }
                    }
                    let margin = (scores[best] - second_v) as i64;
                    let abstain = margin < self.abstain_margin;
                    let path = self.forest.explain_first(&row_buf[best * n_feats..(best + 1) * n_feats], &names);
                    let rule_json: Vec<String> = path
                        .iter()
                        .map(|(fnm, v, op, cut)| {
                            format!("{{\"feat\":{},\"val\":{},\"op\":{},\"cut\":{}}}", json_escape(fnm), v, json_escape(op), cut)
                        })
                        .collect();

                    // Top active schema evidences for glass-box inspection
                    let mut active_slots = Vec::new();
                    for (si, rec) in recs.iter().enumerate() {
                        let tot = rec[0] + rec[1] + rec[2] + rec[3];
                        if tot > 0 {
                            active_slots.push(format!(
                                "{{\"schema\":{},\"counts\":[{},{},{},{}],\"blocks\":[{},{},{},{}]}}",
                                json_escape(schema_label(TOPOLOGY_04[si])),
                                rec[0], rec[1], rec[2], rec[3],
                                rec[4], rec[5], rec[6], rec[7]
                            ));
                        }
                    }
                    blank_jsons.push(format!(
                        "{{\"ctx\":{},\"pred\":{},\"abstain\":{},\"margin\":{},\"abstain_thresh\":{},\"comparisons\":{},\"flops\":0,\"claus_right\":{},\"ep_counts\":[{},{},{},{}],\"scores\":[{},{},{},{}],\"rule0\":[{}],\"active_slots\":[{}]}}",
                        json_escape(&format!("{} _ {} {} {}", prev1, word, nxt1, nxt2)),
                        json_escape(ARTICLES[best]),
                        abstain,
                        margin,
                        self.abstain_margin,
                        total_comps,
                        json_escape(&q.next_agree_right),
                        ep[0], ep[1], ep[2], ep[3],
                        scores[0], scores[1], scores[2], scores[3],
                        rule_json.join(","),
                        active_slots.join(",")
                    ));
                }
            }
            for (w, a) in new_ep {
                ep_map.entry(w).or_insert([0; 4])[a as usize] += 1;
            }
        }
        format!("{{\"blanks\":[{}]}}", blank_jsons.join(","))
    }
}

fn tokenize_spanish(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch == '_' {
            if !cur.is_empty() {
                out.push(cur.to_lowercase());
                cur.clear();
            }
            out.push("_".to_string());
        } else if ch.is_alphanumeric() || ch == ',' || ch == '.' {
            // Keep numbers like 1.035 or 12,3 intact if surrounded by digits
            if (ch == ',' || ch == '.') && cur.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',') && !cur.is_empty() {
                cur.push(ch);
            } else if ch.is_alphanumeric() {
                cur.push(ch);
            } else {
                if !cur.is_empty() {
                    out.push(cur.to_lowercase());
                    cur.clear();
                }
                out.push(ch.to_string());
            }
        } else if ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(cur.to_lowercase());
                cur.clear();
            }
        } else {
            if !cur.is_empty() {
                out.push(cur.to_lowercase());
                cur.clear();
            }
            out.push(ch.to_string());
        }
    }
    if !cur.is_empty() {
        out.push(cur.to_lowercase());
    }
    out
}
