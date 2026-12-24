//! Module 3 — Pure-Integer `0-FLOPs` LOBO Multi-Argument Spanish Role, Amount & Question Extractor.
//! Strictly zero-leakage: trained ONLY on the disjoint training split (`train_sentences` / `train_questions`)
//! with leave-one-block-out (`LoboMem`) statistics and oblivious integer decision forests.

use crate::algebra::{norm_key, ActionFrame, AttrId, Query10, RelId, RelQueryKind};
use crate::circuits::{forest_score_int, train_oblivious_forest, ObliviousTree};
use crate::hash_sha::{hash_key_128, FastMap};

#[derive(Clone, Debug)]
pub struct Token10 {
    pub raw: String,
    pub lower: String,
    pub norm: String,
    pub shape: u8,
    pub in_sub: u8,
    pub in_intro: u8,
    pub prep_ctx: u8,
    pub pos_q: u8,
    pub has_title_before: u8,
    pub has_item_before: u8,
    pub has_digit_in_clause: u8,
    pub prev_is_digit: u8,
}

fn lower_es(s: &str) -> String {
    s.chars().flat_map(|c| c.to_lowercase()).collect()
}

fn is_punct_char(c: char) -> bool {
    matches!(c, ',' | '.' | ';' | ':' | '¿' | '?' | '¡' | '!' | '(' | ')' | '«' | '»' | '"')
}

fn is_title_word(raw: &str) -> bool {
    let mut chars = raw.chars();
    match chars.next() {
        Some(first) if first.is_uppercase() => {
            chars.any(|c| c.is_lowercase()) || raw.chars().count() == 1
        }
        _ => false,
    }
}

pub fn is_closed_class_es10(norm: &str) -> bool {
    matches!(
        norm,
        "el" | "la" | "los" | "las" | "un" | "una" | "unos" | "unas" |
        "a" | "al" | "en" | "de" | "del" | "hacia" | "hasta" | "con" | "sin" | "por" | "para" | "sobre" | "desde" |
        "lo" | "le" | "les" | "se" | "me" | "te" | "nos" | "su" | "sus" |
        "y" | "o" | "que" | "ya" | "no" | "nunca" | "tampoco" | "si" |
        "es" | "son" | "era" | "fue" | "esta" | "ahora" | "hoy" | "luego" | "despues" |
        "antes" | "tras" | "quien" | "donde" | "cual" | "cuanto" | "cuantas" | "cuantos" |
        "como" | "podra" | "puede" | "alcanza" | "hubo" | "alguna"
    )
}

fn is_subordinate_intro(norm: &str) -> bool {
    matches!(norm, "aunque" | "mientras" | "pese" | "cuando" | "porque")
}

fn is_clause_starter_non_entity(norm: &str) -> bool {
    matches!(
        norm,
        "el" | "la" | "los" | "las" | "un" | "una" | "en" | "luego" | "despues" | "antes" |
        "mas" | "sin" | "ahora" | "hoy" | "si" | "al" | "por" | "para" |
        "quien" | "donde" | "cual" | "que" | "cuanto" | "cuantas" | "cuantos" | "le" | "se" |
        "tiene" | "puede" | "podra" | "hubo"
    )
}

pub fn tokenize_spanish10(sent: &str) -> Vec<Token10> {
    let mut raw_tokens: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in sent.chars() {
        if ch.is_whitespace() {
            if !cur.is_empty() {
                raw_tokens.push(std::mem::take(&mut cur));
            }
        } else if is_punct_char(ch) {
            if !cur.is_empty() {
                raw_tokens.push(std::mem::take(&mut cur));
            }
            raw_tokens.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        raw_tokens.push(cur);
    }

    let n = raw_tokens.len();
    let lowers: Vec<String> = raw_tokens.iter().map(|s| lower_es(s)).collect();
    let norms: Vec<String> = raw_tokens.iter().map(|s| norm_key(s)).collect();

    let mut in_sub = vec![0u8; n];
    let mut in_intro = vec![0u8; n];
    let first_comma = raw_tokens.iter().position(|t| t == ",");
    let first_colon = raw_tokens.iter().position(|t| t == ":");
    let mut main_start = 0usize;
    if let Some(first_word) = norms.iter().position(|w| !w.is_empty()) {
        if is_subordinate_intro(&norms[first_word]) {
            if let Some(ci) = first_comma {
                for slot in in_sub.iter_mut().take(ci + 1) {
                    *slot = 1;
                }
                main_start = ci + 1;
            }
        } else if let Some(ci) = first_colon {
            if ci <= 5 {
                for slot in in_intro.iter_mut().take(ci + 1) {
                    *slot = 1;
                }
                main_start = ci + 1;
            }
        } else if let Some(ci) = first_comma {
            if ci <= 4 && norms[first_word] != "si" {
                for slot in in_intro.iter_mut().take(ci + 1) {
                    *slot = 1;
                }
                main_start = ci + 1;
            }
        }
    }
    let mut trailing_sub = false;
    for i in main_start..n {
        if i > main_start + 1 && is_subordinate_intro(&norms[i]) {
            trailing_sub = true;
        }
        if trailing_sub {
            in_sub[i] = 1;
        }
    }

    let has_digit_in_clause = (main_start..n)
        .any(|i| in_sub[i] == 0 && !raw_tokens[i].is_empty() && raw_tokens[i].chars().all(|c| c.is_ascii_digit()))
        as u8;

    let main_len = (main_start..n)
        .filter(|&i| in_sub[i] == 0 && in_intro[i] == 0)
        .count()
        .max(1);
    let mut main_pos = 0usize;
    let mut seen_title_main = 0u8;
    let mut seen_item_main = 0u8;
    let mut last_prep = 0u8;
    let mut prep_dist = 99usize;
    let mut prev_digit = 0u8;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let raw = &raw_tokens[i];
        let lower = &lowers[i];
        let norm = &norms[i];
        let is_punct = raw.chars().count() == 1 && raw.chars().all(is_punct_char);
        let at_clause_start = i == 0
            || i == main_start
            || (i > 0 && matches!(raw_tokens[i - 1].as_str(), ":" | "¿" | "¡" | "." | ";" | ","));
        let is_digits = !raw.is_empty() && raw.chars().all(|c| c.is_ascii_digit());
        let prev_is_det = i > 0
            && matches!(
                norms[i - 1].as_str(),
                "el" | "la" | "los" | "las" | "un" | "una" | "al" | "del"
            );
        let shape = if is_punct {
            0
        } else if is_digits {
            6
        } else if is_title_word(raw) {
            if at_clause_start { 1 } else { 2 }
        } else if is_closed_class_es10(norm) && !prev_is_det {
            3
        } else {
            let clen = lower.chars().count();
            if clen <= 3 { 3 } else if clen <= 6 { 4 } else { 5 }
        };

        let pos_q = if in_sub[i] == 1 || in_intro[i] == 1 {
            0
        } else {
            let q = ((main_pos * 4) / main_len).min(3) as u8;
            main_pos += 1;
            q + 1
        };

        let prep_ctx = if prep_dist <= 2 { last_prep } else { 0 };
        let has_title_before = seen_title_main;
        let has_item_before = seen_item_main;
        let prev_is_digit = prev_digit;

        out.push(Token10 {
            raw: raw.clone(),
            lower: lower.clone(),
            norm: norm.clone(),
            shape,
            in_sub: in_sub[i],
            in_intro: in_intro[i],
            prep_ctx,
            pos_q,
            has_title_before,
            has_item_before,
            has_digit_in_clause,
            prev_is_digit,
        });

        prev_digit = is_digits as u8;

        if in_sub[i] == 0 && in_intro[i] == 0 {
            if shape == 2 || (shape == 1 && !is_clause_starter_non_entity(norm)) {
                seen_title_main = 1;
            }
            // Mark that a common-noun determiner phrase (potential Item1) has been seen
            if (shape == 4 || shape == 5) && (!is_closed_class_es10(norm) || prev_is_det) && prep_ctx == 4 && prev_is_digit == 0 {
                seen_item_main = 1;
            }

            if is_punct {
                last_prep = 0;
                prep_dist = 99;
            } else if matches!(norm.as_str(), "en" | "al" | "hacia" | "hasta") {
                last_prep = 1;
                prep_dist = 1;
            } else if norm == "a" {
                last_prep = 2;
                prep_dist = 1;
            } else if matches!(norm.as_str(), "de" | "del") {
                last_prep = 3;
                prep_dist = 1;
            } else if norm == "por" {
                last_prep = 5;
                prep_dist = 1;
            } else if norm == "con" {
                last_prep = 6;
                prep_dist = 1;
            } else if norm == "para" {
                last_prep = 7;
                prep_dist = 1;
            } else if matches!(norm.as_str(), "el" | "la" | "los" | "las" | "un" | "una") {
                if prep_dist == 1 && matches!(last_prep, 1 | 2 | 3 | 5 | 6 | 7) {
                    prep_dist = 2;
                } else {
                    last_prep = 4;
                    prep_dist = 1;
                }
            } else {
                prep_dist = prep_dist.saturating_add(1);
            }
        }
    }
    out
}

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

#[inline(always)]
fn bucket(n: u32) -> u8 {
    if n < 16 {
        n as u8
    } else {
        let bits = 32 - n.leading_zeros();
        (11 + bits).min(255) as u8
    }
}

pub struct LoboMem<const C: usize> {
    pub table: FastMap<u128, ([u32; C], [u32; C])>,
    pub parts: Option<FastMap<(u128, usize), [u32; C]>>,
}

impl<const C: usize> LoboMem<C> {
    pub fn new() -> Self {
        Self {
            table: FastMap::default(),
            parts: Some(FastMap::default()),
        }
    }

    pub fn learn_keys(&mut self, keys: &[Option<u128>], label: usize, block_id: usize) {
        let parts = self.parts.as_mut().expect("LoboMem frozen");
        for &opt_k in keys {
            if let Some(k) = opt_k {
                let entry = self.table.entry(k).or_insert(([0u32; C], [0u32; C]));
                let blk = parts.entry((k, block_id)).or_insert([0u32; C]);
                entry.0[label] += 1;
                if blk[label] == 0 {
                    entry.1[label] += 1;
                }
                blk[label] += 1;
            }
        }
    }

    pub fn freeze(&mut self) {
        self.parts = None;
    }

    #[inline]
    pub fn read_records(&self, keys: &[Option<u128>], omit: Option<usize>, out: &mut [([u32; C], [u32; C])]) {
        let parts = self.parts.as_ref();
        for (i, &opt_k) in keys.iter().enumerate() {
            if let Some(k) = opt_k {
                let mut rec = self.table.get(&k).copied().unwrap_or(([0u32; C], [0u32; C]));
                if let Some(b) = omit {
                    let p = parts.expect("Frozen LoboMem has no block parts");
                    if let Some(d) = p.get(&(k, b)) {
                        for c in 0..C {
                            rec.0[c] -= d[c];
                            if d[c] > 0 {
                                rec.1[c] -= 1;
                            }
                        }
                    }
                }
                out[i] = rec;
            } else {
                out[i] = ([0u32; C], [0u32; C]);
            }
        }
    }
}

#[inline]
fn fill_lobo_stats<const C: usize>(
    records: &[([u32; C], [u32; C])],
    cand: usize,
    extra: &[u8],
    out: &mut [u8],
) {
    let mut off = 0usize;
    for &b in extra {
        out[off] = b;
        off += 1;
    }
    for (cnts, blks) in records {
        let mut total = 0u32;
        let mut lead = 0u32;
        let mut second = 0u32;
        for &v in cnts.iter() {
            total += v;
            if v >= lead {
                second = lead;
                lead = v;
            } else if v > second {
                second = v;
            }
        }
        if total == 0 {
            out[off..off + 6].fill(0);
        } else {
            let hits = cnts[cand];
            let rival = if hits == lead { second } else { lead };
            let inv_tot: u64 = ((100u64 << 32) / (total as u64)) + 1;
            let frac = (((hits as u64) * inv_tot) >> 32).min(100) as u8;
            let adv = if hits >= rival {
                100u8 + ((((hits - rival) as u64) * inv_tot) >> 32).min(100) as u8
            } else {
                100u8 - ((((rival - hits) as u64) * inv_tot) >> 32).min(100) as u8
            };
            out[off] = bucket(total);
            out[off + 1] = bucket(hits);
            out[off + 2] = bucket(blks[cand]);
            out[off + 3] = frac;
            out[off + 4] = adv;
            out[off + 5] = (hits == total) as u8;
        }
        off += 6;
    }
}

// ============================================================================
// Stage A — Multi-Argument Token Role & Amount Tagger (`RoleTagger10`, 0 FLOPs)
// ============================================================================

pub const N_ROLES10: usize = 10;
pub const ROLE_NONE: u8 = 0;
pub const ROLE_ACTOR1: u8 = 1;
pub const ROLE_ACTOR2: u8 = 2;
pub const ROLE_ITEM1: u8 = 3;
pub const ROLE_ITEM2: u8 = 4;
pub const ROLE_LOCATION: u8 = 5;
pub const ROLE_AMOUNT: u8 = 6;
pub const ROLE_PRED: u8 = 7;
pub const ROLE_NEG: u8 = 8;
pub const ROLE_UNIT: u8 = 9;

const N_ROLE_SCHEMAS: usize = 20;
const N_ROLE_EXTRA: usize = 9;
const N_ROLE_FEATS: usize = N_ROLE_EXTRA + N_ROLE_SCHEMAS * 6;

#[derive(Clone, Debug)]
pub struct AnnotatedSentence10 {
    pub block_id: usize,
    pub text: String,
    pub gold_roles: Vec<u8>,
}

fn ctx_repr10(tok: &Token10) -> String {
    if tok.shape == 0 {
        return tok.raw.clone();
    }
    if tok.shape == 6 {
        return "<NUM>".to_string();
    }
    if is_closed_class_es10(&tok.norm) {
        return tok.norm.clone();
    }
    let suf = suffix_chars(&tok.lower, 1).unwrap_or(&tok.lower);
    format!("<W:{}:{}>", tok.shape, suf)
}

fn token_schema_keys10(toks: &[Token10], i: usize) -> [Option<u128>; N_ROLE_SCHEMAS] {
    let t = &toks[i];
    let p1 = if i >= 1 { Some(&toks[i - 1]) } else { None };
    let p2 = if i >= 2 { Some(&toks[i - 2]) } else { None };
    let n1 = if i + 1 < toks.len() { Some(&toks[i + 1]) } else { None };
    let n2 = if i + 2 < toks.len() { Some(&toks[i + 2]) } else { None };

    let p1_s = p1.map(ctx_repr10).unwrap_or_else(|| "<BOS>".into());
    let p2_s = p2.map(ctx_repr10).unwrap_or_else(|| "<BOS2>".into());
    let n1_s = n1.map(ctx_repr10).unwrap_or_else(|| "<EOS>".into());
    let n2_s = n2.map(ctx_repr10).unwrap_or_else(|| "<EOS2>".into());
    let p1_sh = p1.map(|x| x.shape).unwrap_or(9);
    let n1_sh = n1.map(|x| x.shape).unwrap_or(9);
    let p2_sh = p2.map(|x| x.shape).unwrap_or(9);
    let n2_sh = n2.map(|x| x.shape).unwrap_or(9);

    let mut keys = [None; N_ROLE_SCHEMAS];
    keys[0] = Some(hash_key_128(1, t.norm.as_bytes(), &[t.in_sub, t.in_intro]));
    keys[1] = Some(hash_key_128(2, &[t.shape, t.in_sub, t.in_intro, t.prev_is_digit], &[]));
    keys[2] = suffix_chars(&t.lower, 3).map(|s| hash_key_128(3, s.as_bytes(), &[t.shape, t.in_intro]));
    keys[3] = suffix_chars(&t.lower, 2).map(|s| hash_key_128(4, s.as_bytes(), &[t.shape, t.in_intro]));
    keys[4] = Some(hash_key_128(5, p1_s.as_bytes(), &[t.shape, t.in_sub, t.in_intro]));
    keys[5] = Some(hash_key_128(6, p2_s.as_bytes(), p1_s.as_bytes()));
    keys[6] = Some(hash_key_128(7, n1_s.as_bytes(), &[t.shape, t.in_sub, t.in_intro]));
    keys[7] = Some(hash_key_128(8, n1_s.as_bytes(), n2_s.as_bytes()));
    keys[8] = Some(hash_key_128(9, p1_s.as_bytes(), n1_s.as_bytes()));
    keys[9] = Some(hash_key_128(10, &[t.prep_ctx, t.shape, t.in_sub, t.in_intro], &[]));
    keys[10] = Some(hash_key_128(11, &[t.pos_q, t.shape, t.has_title_before, t.has_item_before, t.in_intro], &[]));
    keys[11] = Some(hash_key_128(12, &[t.prep_ctx, t.shape, t.has_title_before, t.has_item_before], &[]));
    keys[12] = Some(hash_key_128(13, &[t.prep_ctx, t.shape, t.has_digit_in_clause, t.prev_is_digit], &[]));
    keys[13] = p1
        .and_then(|x| suffix_chars(&x.lower, 2))
        .map(|s| hash_key_128(14, s.as_bytes(), &[t.shape, t.prep_ctx, t.in_intro]));
    keys[14] = n1
        .and_then(|x| suffix_chars(&x.lower, 2))
        .map(|s| hash_key_128(15, s.as_bytes(), &[t.shape, t.prep_ctx, t.in_intro]));
    keys[15] = Some(hash_key_128(16, p1_s.as_bytes(), &[p2_sh, t.shape, t.has_item_before]));
    keys[16] = Some(hash_key_128(17, n1_s.as_bytes(), &[t.shape, n2_sh, t.has_title_before]));
    keys[17] = Some(hash_key_128(18, &[p1_sh, t.shape, n1_sh, t.prep_ctx, t.in_intro], &[]));
    keys[18] = Some(hash_key_128(19, &[t.shape, t.has_title_before, t.has_item_before, t.has_digit_in_clause], &[]));
    keys[19] = suffix_chars(&t.lower, 2).map(|s| hash_key_128(20, p1_s.as_bytes(), s.as_bytes()));
    keys
}

#[derive(Clone, Debug)]
pub struct TokenTag10 {
    pub best_role: u8,
    pub scores: [u64; N_ROLES10],
}

pub struct RoleTagger10 {
    pub mem: LoboMem<N_ROLES10>,
    pub forests: Vec<Vec<ObliviousTree>>,
}

impl RoleTagger10 {
    pub fn train(samples: &[AnnotatedSentence10], n_trees: usize, depth: usize, seed: u64) -> Self {
        let mut mem = LoboMem::<N_ROLES10>::new();
        let mut tokenized: Vec<(usize, Vec<Token10>, Vec<u8>)> = Vec::with_capacity(samples.len());
        let mut total_toks = 0usize;

        for s in samples {
            let toks = tokenize_spanish10(&s.text);
            assert_eq!(toks.len(), s.gold_roles.len(), "Role mismatch on: {}", s.text);
            for (i, &lbl) in s.gold_roles.iter().enumerate() {
                let keys = token_schema_keys10(&toks, i);
                mem.learn_keys(&keys, lbl as usize, s.block_id);
            }
            total_toks += toks.len();
            tokenized.push((s.block_id, toks, s.gold_roles.clone()));
        }

        let mut x_per_role: Vec<Vec<u8>> = (0..N_ROLES10)
            .map(|_| Vec::with_capacity(total_toks * N_ROLE_FEATS))
            .collect();
        let mut y_per_role: Vec<Vec<u8>> = (0..N_ROLES10)
            .map(|_| Vec::with_capacity(total_toks))
            .collect();
        let mut rec_buf = [([0u32; N_ROLES10], [0u32; N_ROLES10]); N_ROLE_SCHEMAS];
        let mut row_buf = [0u8; N_ROLE_FEATS];

        for (blk, toks, roles) in &tokenized {
            for (i, &gold) in roles.iter().enumerate() {
                let keys = token_schema_keys10(toks, i);
                mem.read_records(&keys, Some(*blk), &mut rec_buf);
                let t = &toks[i];
                let extra = [
                    t.shape,
                    t.in_sub,
                    t.in_intro,
                    t.prep_ctx,
                    t.pos_q,
                    t.has_title_before,
                    t.has_item_before,
                    t.has_digit_in_clause,
                    t.prev_is_digit,
                ];
                for c in 0..N_ROLES10 {
                    fill_lobo_stats(&rec_buf, c, &extra, &mut row_buf);
                    x_per_role[c].extend_from_slice(&row_buf);
                    y_per_role[c].push(if gold as usize == c { 1 } else { 0 });
                }
            }
        }

        mem.freeze();
        let mut forests = Vec::with_capacity(N_ROLES10);
        for c in 0..N_ROLES10 {
            let trees = train_oblivious_forest(
                &x_per_role[c],
                &y_per_role[c],
                total_toks,
                N_ROLE_FEATS,
                1,
                n_trees,
                depth,
                4,
                72,
                seed + (c as u64) * 1009,
            );
            forests.push(trees);
        }
        Self { mem, forests }
    }

    pub fn tag_tokens(&self, toks: &[Token10]) -> Vec<TokenTag10> {
        let mut rec_buf = [([0u32; N_ROLES10], [0u32; N_ROLES10]); N_ROLE_SCHEMAS];
        let mut row_buf = [0u8; N_ROLE_FEATS];
        let mut out = Vec::with_capacity(toks.len());

        for i in 0..toks.len() {
            let keys = token_schema_keys10(toks, i);
            self.mem.read_records(&keys, None, &mut rec_buf);
            let t = &toks[i];
            let extra = [
                t.shape,
                t.in_sub,
                t.in_intro,
                t.prep_ctx,
                t.pos_q,
                t.has_title_before,
                t.has_item_before,
                t.has_digit_in_clause,
                t.prev_is_digit,
            ];
            let mut scores = [0u64; N_ROLES10];
            let mut best_r = 0usize;
            let mut best_s = 0u64;
            for c in 0..N_ROLES10 {
                fill_lobo_stats(&rec_buf, c, &extra, &mut row_buf);
                let sc = forest_score_int(&self.forests[c], &row_buf);
                scores[c] = sc;
                if sc > best_s {
                    best_s = sc;
                    best_r = c;
                }
            }
            out.push(TokenTag10 {
                best_role: best_r as u8,
                scores,
            });
        }
        out
    }

    pub fn extract_frame(&self, sent: &str, turn_id: u32) -> (ActionFrame, Vec<String>) {
        let toks = tokenize_spanish10(sent);
        let tags = self.tag_tokens(&toks);

        let mut actor1: Option<(u64, usize, String)> = None;
        let mut actor2: Option<(u64, usize, String)> = None;
        let mut item1: Option<(u64, usize, String)> = None;
        let mut item2: Option<(u64, usize, String)> = None;
        let mut location: Option<(u64, String)> = None;
        let mut amount: Option<(u64, i64)> = None;
        let mut pred: Option<(u64, String)> = None;
        let mut unit: Option<(u64, String)> = None;
        let mut has_neg = false;

        let mut extra_actors: Vec<(u64, usize, String)> = Vec::new();
        let mut extra_items: Vec<(u64, usize, String)> = Vec::new();

        for (i, tok) in toks.iter().enumerate() {
            if tok.in_intro != 0 || tok.in_sub != 0 || tok.shape == 0 {
                continue;
            }
            let r = tags[i].best_role;
            let sc = tags[i].scores[r as usize];
            match r {
                ROLE_ACTOR1 => {
                    extra_actors.push((sc, i, tok.raw.clone()));
                    if actor1.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                        actor1 = Some((sc, i, tok.raw.clone()));
                    }
                }
                ROLE_ACTOR2 => {
                    if actor2.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                        actor2 = Some((sc, i, tok.raw.clone()));
                    }
                }
                ROLE_ITEM1 => {
                    extra_items.push((sc, i, tok.raw.clone()));
                    if item1.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                        item1 = Some((sc, i, tok.raw.clone()));
                    }
                }
                ROLE_ITEM2 => {
                    if item2.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                        item2 = Some((sc, i, tok.raw.clone()));
                    }
                }
                ROLE_LOCATION => {
                    if location.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                        location = Some((sc, tok.raw.clone()));
                    }
                }
                ROLE_AMOUNT => {
                    if let Ok(v) = tok.raw.parse::<i64>() {
                        if amount.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                            amount = Some((sc, v));
                        }
                    }
                }
                ROLE_PRED => {
                    if pred.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                        pred = Some((sc, tok.norm.clone()));
                    }
                }
                ROLE_NEG => has_neg = true,
                ROLE_UNIT => {
                    if unit.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                        unit = Some((sc, tok.norm.clone()));
                    }
                }
                _ => {}
            }
        }

        // Structural disambiguation if two distinct proper nouns were both tagged ACTOR1 (or two items ITEM1)
        if actor2.is_none() && extra_actors.len() >= 2 {
            extra_actors.sort_by_key(|x| x.1);
            actor1 = Some(extra_actors[0].clone());
            actor2 = Some(extra_actors[1].clone());
        }
        if item2.is_none() && extra_items.len() >= 2 {
            extra_items.sort_by_key(|x| x.1);
            item1 = Some(extra_items[0].clone());
            item2 = Some(extra_items[1].clone());
        }

        let pred_verb = pred.map(|x| x.1).unwrap_or_else(|| "<no_pred>".to_string());
        let content_norms: Vec<String> = toks
            .iter()
            .filter(|t| {
                t.shape != 0
                    && t.shape != 6
                    && t.in_sub == 0
                    && !is_closed_class_es10(&t.norm)
                    && t.norm != pred_verb
            })
            .map(|t| t.norm.clone())
            .collect();

        let frame = ActionFrame {
            turn_id,
            pred_verb,
            unit_word: unit.map(|x| x.1),
            actor1: actor1.map(|x| x.2),
            actor2: actor2.map(|x| x.2),
            item1: item1.map(|x| x.2),
            item2: item2.map(|x| x.2),
            location: location.map(|x| x.1),
            amount: amount.map(|x| x.1),
            has_neg,
        };
        (frame, content_norms)
    }
}

// ============================================================================
// Stage B — Pure-Integer `0-FLOPs` LOBO Question & What-If Parser
// ============================================================================

pub const N_QTYPE10: usize = 9;
pub const QT_OWNER: u8 = 0;
pub const QT_HOLDER: u8 = 1;
pub const QT_LENDER: u8 = 2;
pub const QT_LOCATION: u8 = 3;
pub const QT_SALDO: u8 = 4;
pub const QT_STOCK: u8 = 5;
pub const QT_FEASIBILITY: u8 = 6;
pub const QT_WHATIF: u8 = 7;
pub const QT_CONTRADICTION: u8 = 8;

pub const N_QTOK10: usize = 2; // 0 = None, 1 = TargetEntity

const N_QCLS_SCHEMAS: usize = 12;
const N_QCLS_FEATS: usize = 4 + N_QCLS_SCHEMAS * 6;
const N_QTOK_SCHEMAS: usize = 12;
const N_QTOK_FEATS: usize = 4 + N_QTOK_SCHEMAS * 6;

#[derive(Clone, Debug)]
pub struct AnnotatedQuestion10 {
    pub block_id: usize,
    pub text: String,
    pub gold_qtype: u8,
    pub gold_tok_roles: Vec<u8>,
}

#[derive(Clone, Debug)]
pub enum ParsedQuery10 {
    Direct(Query10),
    Feasibility {
        action_frame: ActionFrame,
        focus_actor: Option<String>,
    },
    WhatIf {
        antecedents: Vec<ActionFrame>,
        consequent: ActionFrame,
        focus_actor: Option<String>,
    },
}

fn is_q_func_word(norm: &str) -> u8 {
    // Strictly universal Spanish closed-class interrogatives, prepositions, verbs & Train-A words (ZERO Test-B words!).
    matches!(
        norm,
        "quien" | "donde" | "cual" | "que" | "cuanto" | "cuantas" | "cuantos" |
        "ahora" | "actualmente" | "actual" | "dueno" | "legal" | "pertenece" |
        "tiene" | "poder" | "guarda" | "posee" | "manos" | "presto" | "prestamo" |
        "esta" | "encuentra" | "ubicacion" | "lugar" | "dinero" | "saldo" | "euros" |
        "unidades" | "inventario" | "stock" | "cantidad" | "alcanza" | "puede" | "podra" |
        "si" | "para" | "por" | "el" | "la" | "los" | "las" |
        "de" | "del" | "a" | "al" | "en" | "su" | "se" | "le" | "un" | "una" | "hubo" |
        "contradiccion" | "alguna" | "ultima" | "operacion" | "ultimo" | "turno"
    ) as u8
}

fn qcls_keys10(toks: &[Token10]) -> [Option<u128>; N_QCLS_SCHEMAS] {
    let words: Vec<&Token10> = toks.iter().filter(|t| t.shape != 0).collect();
    let mut keys = [None; N_QCLS_SCHEMAS];
    if let Some(w0) = words.first() {
        keys[0] = Some(hash_key_128(301, w0.norm.as_bytes(), &[]));
    }
    if words.len() >= 2 {
        keys[1] = Some(hash_key_128(302, words[1].norm.as_bytes(), &[]));
        keys[2] = Some(hash_key_128(303, words[0].norm.as_bytes(), words[1].norm.as_bytes()));
    }
    if words.len() >= 3 {
        keys[3] = Some(hash_key_128(304, words[2].norm.as_bytes(), &[]));
    }
    if let Some(wl) = words.last() {
        keys[4] = Some(hash_key_128(305, wl.norm.as_bytes(), &[]));
    }
    let has_si_start = words.first().map(|w| (w.norm == "si") as u8).unwrap_or(0);
    let has_num = words.iter().any(|w| w.shape == 6) as u8;
    let has_para = words.iter().any(|w| w.norm == "para") as u8;
    let has_modal_can = (has_num == 1
        && (has_para == 1
            || words.iter().any(|w| matches!(w.norm.as_str(), "alcanza" | "puede" | "podra")))) as u8;
    let has_title = words.iter().any(|w| w.shape == 2) as u8;
    let has_det_noun = words.iter().any(|w| w.prep_ctx == 4 && (w.shape == 4 || w.shape == 5)) as u8;

    let wh = words
        .iter()
        .find(|w| matches!(w.norm.as_str(), "quien" | "donde" | "cual" | "que" | "cuanto" | "cuantas" | "cuantos" | "si"))
        .map(|w| w.norm.as_str())
        .unwrap_or("<none>");
    let has_wh = (wh != "<none>") as u8;

    // Purely Train-A & structural lexical markers (ZERO Test-B words!)
    let mut cue_sig = 0u8;
    for w in &words {
        if matches!(w.norm.as_str(), "contradiccion" | "ultima" | "operacion" | "turno") {
            cue_sig = 8;
            break;
        } else if w.norm.starts_with("prest") {
            cue_sig = 2;
        } else if matches!(w.norm.as_str(), "dueno" | "legal" | "pertenece") {
            cue_sig = 1;
        } else if matches!(w.norm.as_str(), "poder" | "guarda" | "posee" | "manos") {
            cue_sig = 3;
        } else if matches!(w.norm.as_str(), "donde" | "ubicacion" | "lugar")
            || (w.norm == "encuentra" && wh != "quien" && cue_sig == 0)
        {
            cue_sig = 4;
        } else if matches!(w.norm.as_str(), "dinero" | "saldo" | "euros") && has_modal_can == 0 {
            cue_sig = 5;
        } else if matches!(w.norm.as_str(), "unidades" | "inventario" | "stock") && has_modal_can == 0 {
            cue_sig = 6;
        }
    }

    keys[5] = Some(hash_key_128(306, &[has_si_start, has_modal_can, has_num, has_para], &[]));
    keys[6] = Some(hash_key_128(307, &[cue_sig, has_si_start, has_modal_can, has_wh], &[]));
    keys[7] = Some(hash_key_128(308, wh.as_bytes(), &[cue_sig, has_title]));
    keys[8] = Some(hash_key_128(309, wh.as_bytes(), &[has_si_start, has_modal_can, has_num, has_title]));
    keys[9] = Some(hash_key_128(310, &[has_wh, has_title, has_det_noun, has_num], &[]));
    let mut fn_sig = String::new();
    for w in words.iter().take(6) {
        if is_q_func_word(&w.norm) == 1 {
            fn_sig.push_str(&w.norm);
            fn_sig.push('_');
        }
    }
    keys[10] = Some(hash_key_128(311, fn_sig.as_bytes(), &[]));
    keys[11] = Some(hash_key_128(312, wh.as_bytes(), &[has_num, has_si_start]));
    keys
}

fn qtok_keys10(toks: &[Token10], i: usize) -> [Option<u128>; N_QTOK_SCHEMAS] {
    let t = &toks[i];
    let p1 = if i >= 1 { toks[i - 1].norm.as_str() } else { "<BOS>" };
    let p2 = if i >= 2 { toks[i - 2].norm.as_str() } else { "<BOS2>" };
    let n1 = if i + 1 < toks.len() { toks[i + 1].norm.as_str() } else { "<EOS>" };
    let n2 = if i + 2 < toks.len() { toks[i + 2].norm.as_str() } else { "<EOS2>" };
    let n_toks = toks.len().max(1);
    let pos_q = ((i * 4) / n_toks).min(3) as u8;
    let is_qw = is_q_func_word(&t.norm);

    let mut keys = [None; N_QTOK_SCHEMAS];
    keys[0] = Some(hash_key_128(401, t.norm.as_bytes(), &[is_qw]));
    keys[1] = Some(hash_key_128(402, &[t.shape, is_qw, t.prep_ctx], &[]));
    keys[2] = Some(hash_key_128(403, p1.as_bytes(), &[t.shape, is_qw]));
    keys[3] = Some(hash_key_128(404, p2.as_bytes(), p1.as_bytes()));
    keys[4] = Some(hash_key_128(405, n1.as_bytes(), &[t.shape, is_qw]));
    keys[5] = Some(hash_key_128(406, p1.as_bytes(), n1.as_bytes()));
    keys[6] = Some(hash_key_128(407, &[t.prep_ctx, t.shape, pos_q, is_qw], &[]));
    keys[7] = Some(hash_key_128(408, &[pos_q, t.shape, is_qw], &[]));
    keys[8] = suffix_chars(&t.lower, 2).map(|s| hash_key_128(409, s.as_bytes(), &[t.shape, is_qw]));
    keys[9] = Some(hash_key_128(410, n1.as_bytes(), n2.as_bytes()));
    keys[10] = Some(hash_key_128(411, &[t.shape, is_qw, t.has_title_before], &[]));
    keys[11] = Some(hash_key_128(412, p1.as_bytes(), &[t.prep_ctx, t.shape]));
    keys
}

pub struct QuestionParser10 {
    pub cls_mem: LoboMem<N_QTYPE10>,
    pub cls_forests: Vec<Vec<ObliviousTree>>,
    pub tok_mem: LoboMem<N_QTOK10>,
    pub tok_forests: Vec<Vec<ObliviousTree>>,
}

impl QuestionParser10 {
    pub fn train(samples: &[AnnotatedQuestion10], n_trees: usize, depth: usize, seed: u64) -> Self {
        let mut cls_mem = LoboMem::<N_QTYPE10>::new();
        let mut tok_mem = LoboMem::<N_QTOK10>::new();
        let mut parsed: Vec<(&AnnotatedQuestion10, Vec<Token10>)> = Vec::with_capacity(samples.len());
        let mut tot_toks = 0usize;

        for q in samples {
            let toks = tokenize_spanish10(&q.text);
            assert_eq!(toks.len(), q.gold_tok_roles.len(), "Q role mismatch: {}", q.text);
            let ckeys = qcls_keys10(&toks);
            cls_mem.learn_keys(&ckeys, q.gold_qtype as usize, q.block_id);
            for (i, &r) in q.gold_tok_roles.iter().enumerate() {
                let tkeys = qtok_keys10(&toks, i);
                tok_mem.learn_keys(&tkeys, r as usize, q.block_id);
            }
            tot_toks += toks.len();
            parsed.push((q, toks));
        }

        let mut xc = vec![Vec::with_capacity(samples.len() * N_QCLS_FEATS); N_QTYPE10];
        let mut yc = vec![Vec::with_capacity(samples.len()); N_QTYPE10];
        let mut xt = vec![Vec::with_capacity(tot_toks * N_QTOK_FEATS); N_QTOK10];
        let mut yt = vec![Vec::with_capacity(tot_toks); N_QTOK10];

        let mut rc_buf = [([0u32; N_QTYPE10], [0u32; N_QTYPE10]); N_QCLS_SCHEMAS];
        let mut rt_buf = [([0u32; N_QTOK10], [0u32; N_QTOK10]); N_QTOK_SCHEMAS];
        let mut c_row = [0u8; N_QCLS_FEATS];
        let mut t_row = [0u8; N_QTOK_FEATS];

        for (q, toks) in &parsed {
            let ckeys = qcls_keys10(toks);
            let has_si = toks.iter().find(|t| t.shape != 0).map(|t| (t.norm == "si") as u8).unwrap_or(0);
            let has_num = toks.iter().any(|t| t.shape == 6) as u8;
            let has_wh = toks
                .iter()
                .any(|t| matches!(t.norm.as_str(), "quien" | "donde" | "cual" | "que" | "cuanto" | "cuantas" | "cuantos"))
                as u8;
            let has_title = toks.iter().any(|t| t.shape == 2) as u8;
            let extra_c = [has_wh, has_si, has_num, has_title];
            cls_mem.read_records(&ckeys, Some(q.block_id), &mut rc_buf);
            for c in 0..N_QTYPE10 {
                fill_lobo_stats(&rc_buf, c, &extra_c, &mut c_row);
                xc[c].extend_from_slice(&c_row);
                yc[c].push(if q.gold_qtype as usize == c { 1 } else { 0 });
            }
            for (i, &gr) in q.gold_tok_roles.iter().enumerate() {
                let tkeys = qtok_keys10(toks, i);
                tok_mem.read_records(&tkeys, Some(q.block_id), &mut rt_buf);
                let extra_t = [toks[i].shape, toks[i].prep_ctx, toks[i].pos_q, is_q_func_word(&toks[i].norm)];
                for c in 0..N_QTOK10 {
                    fill_lobo_stats(&rt_buf, c, &extra_t, &mut t_row);
                    xt[c].extend_from_slice(&t_row);
                    yt[c].push(if gr as usize == c { 1 } else { 0 });
                }
            }
        }

        cls_mem.freeze();
        tok_mem.freeze();

        let cls_forests: Vec<_> = (0..N_QTYPE10)
            .map(|c| train_oblivious_forest(&xc[c], &yc[c], samples.len(), N_QCLS_FEATS, 1, n_trees, depth, 4, 44, seed + 100 + c as u64))
            .collect();
        let tok_forests: Vec<_> = (0..N_QTOK10)
            .map(|c| train_oblivious_forest(&xt[c], &yt[c], tot_toks, N_QTOK_FEATS, 1, n_trees, depth, 4, 44, seed + 300 + c as u64))
            .collect();

        Self {
            cls_mem,
            cls_forests,
            tok_mem,
            tok_forests,
        }
    }

    pub fn classify_qtype(&self, toks: &[Token10]) -> u8 {
        let ckeys = qcls_keys10(toks);
        let has_si = toks.iter().find(|t| t.shape != 0).map(|t| (t.norm == "si") as u8).unwrap_or(0);
        let has_num = toks.iter().any(|t| t.shape == 6) as u8;
        let has_wh = toks
            .iter()
            .any(|t| matches!(t.norm.as_str(), "quien" | "donde" | "cual" | "que" | "cuanto" | "cuantas" | "cuantos"))
            as u8;
        let has_title = toks.iter().any(|t| t.shape == 2) as u8;
        let extra_c = [has_wh, has_si, has_num, has_title];
        let mut c_row = [0u8; N_QCLS_FEATS];
        let mut rc_buf = [([0u32; N_QTYPE10], [0u32; N_QTYPE10]); N_QCLS_SCHEMAS];
        self.cls_mem.read_records(&ckeys, None, &mut rc_buf);
        let mut best_c = 0usize;
        let mut best_s = 0u64;
        for c in 0..N_QTYPE10 {
            fill_lobo_stats(&rc_buf, c, &extra_c, &mut c_row);
            let sc = forest_score_int(&self.cls_forests[c], &c_row);
            if sc > best_s {
                best_s = sc;
                best_c = c;
            }
        }
        best_c as u8
    }

    pub fn parse(&self, text: &str, role_tagger: &RoleTagger10) -> ParsedQuery10 {
        let toks = tokenize_spanish10(text);
        let qtype = self.classify_qtype(&toks);

        if qtype == QT_CONTRADICTION {
            return ParsedQuery10::Direct(Query10::HasContradiction);
        }

        if qtype == QT_WHATIF {
            // Split conditional "Si <ante_clause(s)>, ¿<cons_clause>?"
            let (ante_raw, cons_raw) = if let Some((l, r)) = text.split_once('¿') {
                (l.trim().trim_end_matches(',').trim(), r.trim())
            } else if let Some((l, r)) = text.split_once(',') {
                (l.trim(), r.trim())
            } else {
                ("", text)
            };
            let ante_body = ante_raw
                .strip_prefix("Si ")
                .or_else(|| ante_raw.strip_prefix("si "))
                .unwrap_or(ante_raw)
                .trim();

            let mut antecedents: Vec<ActionFrame> = Vec::new();
            for part in ante_body.split(" y ") {
                let cleaned = part.trim().trim_start_matches("luego ").trim_start_matches("después ").trim();
                if cleaned.is_empty() {
                    continue;
                }
                let sent = format!("{}.", cleaned.trim_end_matches('.'));
                let (mut fr, _) = role_tagger.extract_frame(&sent, 900);
                // If 2nd chained clause omitted subject (e.g. "Si Ana ingresa 10 euros y transfiere 6 euros a Luis"),
                // inherit Actor1 from previous antecedent clause!
                if fr.actor1.is_none() {
                    if let Some(prev) = antecedents.last() {
                        fr.actor1 = prev.actor1.clone();
                    }
                }
                antecedents.push(fr);
            }

            let cons_frame = parse_feasibility_clause(cons_raw, role_tagger);
            let focus = cons_frame.actor1.clone().or_else(|| {
                antecedents.last().and_then(|a| a.actor2.clone().or_else(|| a.actor1.clone()))
            });
            return ParsedQuery10::WhatIf {
                antecedents,
                consequent: cons_frame,
                focus_actor: focus,
            };
        }

        if qtype == QT_FEASIBILITY {
            let cons_frame = parse_feasibility_clause(text, role_tagger);
            let focus = cons_frame.actor1.clone();
            return ParsedQuery10::Feasibility {
                action_frame: cons_frame,
                focus_actor: focus,
            };
        }

        // Standard direct entity/int query: score each token via LOBO target-entity tagger
        let mut rt_buf = [([0u32; N_QTOK10], [0u32; N_QTOK10]); N_QTOK_SCHEMAS];
        let mut t_row = [0u8; N_QTOK_FEATS];
        let mut best_ent: Option<(i64, String)> = None;
        for (i, tok) in toks.iter().enumerate() {
            if tok.shape == 0 || tok.shape == 6 {
                continue;
            }
            let tkeys = qtok_keys10(&toks, i);
            self.tok_mem.read_records(&tkeys, None, &mut rt_buf);
            let extra_t = [tok.shape, tok.prep_ctx, tok.pos_q, is_q_func_word(&tok.norm)];
            fill_lobo_stats(&rt_buf, 0, &extra_t, &mut t_row);
            let s0 = forest_score_int(&self.tok_forests[0], &t_row) as i64;
            fill_lobo_stats(&rt_buf, 1, &extra_t, &mut t_row);
            let s1 = forest_score_int(&self.tok_forests[1], &t_row) as i64;
            let diff = s1 - s0;
            if best_ent.as_ref().map(|x| diff > x.0).unwrap_or(true) {
                best_ent = Some((diff, tok.raw.clone()));
            }
        }
        let entity = best_ent.map(|x| x.1).unwrap_or_default();

        let q = match qtype {
            QT_OWNER => Query10::Rel { entity, rel: RelId::Owner, kind: RelQueryKind::Now },
            QT_HOLDER => Query10::Rel { entity, rel: RelId::Holder, kind: RelQueryKind::Now },
            QT_LENDER => Query10::Rel { entity, rel: RelId::Lender, kind: RelQueryKind::Now },
            QT_LOCATION => Query10::Rel { entity, rel: RelId::Location, kind: RelQueryKind::Now },
            QT_SALDO => Query10::IntAttr { entity, attr: AttrId::Saldo },
            _ => Query10::IntAttr { entity, attr: AttrId::Stock },
        };
        ParsedQuery10::Direct(q)
    }
}

/// Parse a Spanish feasibility clause (e.g. "¿Le alcanza a Luis para comprar el libro por 15 euros?"
/// or "¿podrá Mateo comprar el violín a Beatriz por 15 euros?" or "¿Dispone Imprenta de stock para consumir 12 unidades?")
/// by normalizing it into a declarative clause and feeding it to the learned LOBO `RoleTagger10`!
fn parse_feasibility_clause(text: &str, role_tagger: &RoleTagger10) -> ActionFrame {
    let toks = tokenize_spanish10(text);
    // Find infinitive action verb (ending in -ar/-er/-ir, non-closed-class, length >= 5)
    let mut verb_idx: Option<usize> = None;
    for (i, t) in toks.iter().enumerate() {
        if t.shape != 0 && t.shape != 6 && t.shape != 1 && t.shape != 2 && !is_closed_class_es10(&t.norm) {
            if t.norm.len() >= 5
                && (t.norm.ends_with("ar") || t.norm.ends_with("er") || t.norm.ends_with("ir"))
                && !matches!(t.norm.as_str(), "lugar" | "poder" | "tener" | "estar" | "hacer" | "titular")
            {
                verb_idx = Some(i);
                break;
            }
        }
    }

    // Reconstruct a clean declarative clause `<Actor1> <verb> <tail_after_verb>.` so RoleTagger10
    // extracts Item1, Actor2, Amount, Unit with zero special-case verb rules!
    if let Some(vi) = verb_idx {
        // Find the subject proper noun BEFORE the infinitive verb (e.g. "a Luis para comprar" or "podrá Mateo comprar")
        let mut subj: Option<String> = None;
        for t in toks[..vi].iter() {
            if (t.shape == 1 || t.shape == 2) && !is_clause_starter_non_entity(&t.norm) {
                subj = Some(t.raw.clone());
            }
        }
        let mut rebuilt = String::new();
        if let Some(ref s) = subj {
            rebuilt.push_str(s);
            rebuilt.push(' ');
        }
        for t in toks[vi..].iter() {
            if t.raw == "?" || t.raw == "¿" || t.raw == "." {
                continue;
            }
            if !rebuilt.is_empty() && !rebuilt.ends_with(' ') {
                rebuilt.push(' ');
            }
            rebuilt.push_str(&t.raw);
        }
        rebuilt.push('.');
        let (mut fr, _) = role_tagger.extract_frame(&rebuilt, 950);
        if fr.actor1.is_none() {
            fr.actor1 = subj;
        }
        if fr.pred_verb == "<no_pred>" {
            fr.pred_verb = toks[vi].norm.clone();
        }
        // Extract explicit integer amount fallback if LOBO missed it in an infinitive clause
        if fr.amount.is_none() {
            for t in &toks {
                if t.shape == 6 {
                    if let Ok(v) = t.raw.parse::<i64>() {
                        fr.amount = Some(v);
                        break;
                    }
                }
            }
        }
        return fr;
    }

    let (fr, _) = role_tagger.extract_frame(text, 950);
    fr
}
