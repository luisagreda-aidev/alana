//! Module 2 — Pure-Integer `0-FLOPs` LOBO Natural-Language Spanish Extractor:
//! - Stage A: Token-level O(L) Role Tagger (18 multiscale LOBO schemas + 9 ObliviousTree integer forests + exact integer margins)
//! - Stage B: Indexed Consequence-Driven Predicate-to-Operation Induction (ZERO supporting-sentence labels)
//! - Stage C: Pure-Integer `0-FLOPs` LOBO Question Parser (`QueryKind`, `RelType`, `target_entity`, `ref_value`)
//!
//! ZERO floating-point operations in inference, ZERO external NLP libraries, ZERO UPOS tags,
//! ZERO hardcoded test templates.

use std::collections::BTreeSet;

use crate::circuits::{forest_score_int, train_oblivious_forest, ObliviousTree};
use crate::hash_sha::{hash_key_128, FastMap};
use crate::state::{
    norm_key, Event, Modality, Polarity, Query, QueryKind, RelType, WorldOp, WorldState,
    SPANISH_ACTION_OPS,
};

// ---------------------------------------------------------------------------
// Tokenization & O(L) Spanish morphosyntactic registers (closed-class only)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Token {
    pub raw: String,
    pub lower: String,
    pub norm: String,
    pub shape: u8,
    pub in_sub: u8,
    pub in_intro: u8,
    pub prep_ctx: u8,
    pub pos_q: u8,
    pub has_title_before: u8,
    pub clause_has_lo: u8,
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

fn is_subordinate_intro(norm: &str) -> bool {
    matches!(norm, "aunque" | "mientras" | "pese" | "cuando" | "porque")
}

/// Split raw Spanish sentence into tokens and compute strictly O(L) causal syntactic registers.
pub fn tokenize_spanish(sent: &str) -> Vec<Token> {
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

    // Pass 1 (O(L)): identify subordinate clause spans and short sentence-initial framing adjuncts (before initial `:` or `,`).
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
            if ci <= 5 {
                for slot in in_intro.iter_mut().take(ci + 1) {
                    *slot = 1;
                }
                main_start = ci + 1;
            }
        }
    }
    // Also mark trailing subordinate clause introduced mid-sentence (after main_start)
    let mut trailing_sub = false;
    for i in main_start..n {
        if i > main_start + 1 && is_subordinate_intro(&norms[i]) {
            trailing_sub = true;
        }
        if trailing_sub {
            in_sub[i] = 1;
        }
    }

    // Check if main clause has fronted-object clitic "lo"/"la" followed by a verb/word (not determiner at start).
    let mut clause_has_lo = 0u8;
    for i in (main_start + 1)..n {
        if in_sub[i] == 0 && matches!(norms[i].as_str(), "lo" | "los" | "las") {
            clause_has_lo = 1;
            break;
        }
        if in_sub[i] == 0
            && norms[i] == "la"
            && i >= main_start + 2
            && matches!(norms[i - 1].as_str(), "la" | "el") == false
            && i + 1 < n
            && !matches!(norms[i + 1].as_str(), "de" | "en" | "a")
            && !is_title_word(&raw_tokens[i + 1])
            && i + 2 < n
            && is_title_word(&raw_tokens[i + 2])
        {
            clause_has_lo = 1;
            break;
        }
    }

    let main_len = (main_start..n).filter(|&i| in_sub[i] == 0 && in_intro[i] == 0).count().max(1);
    let mut main_pos = 0usize;
    let mut seen_title_main = 0u8;
    let mut last_prep = 0u8;
    let mut prep_dist = 99usize;

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let raw = &raw_tokens[i];
        let lower = &lowers[i];
        let norm = &norms[i];
        let is_punct = raw.chars().count() == 1 && raw.chars().all(is_punct_char);
        let at_clause_start = i == 0
            || i == main_start
            || (i > 0 && matches!(raw_tokens[i - 1].as_str(), ":" | "¿" | "¡" | "." | ";"));
        let shape = if is_punct {
            0
        } else if raw.chars().all(|c| c.is_ascii_digit()) {
            6
        } else if is_title_word(raw) {
            if at_clause_start { 1 } else { 2 }
        } else if is_closed_class_es(norm) {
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

        out.push(Token {
            raw: raw.clone(),
            lower: lower.clone(),
            norm: norm.clone(),
            shape,
            in_sub: in_sub[i],
            in_intro: in_intro[i],
            prep_ctx,
            pos_q,
            has_title_before,
            clause_has_lo,
        });

        // Advance O(L) causal state registers
        if in_sub[i] == 0 && in_intro[i] == 0 {
            if shape == 2 || (shape == 1 && !matches!(norm.as_str(),
                "el" | "la" | "los" | "las" | "un" | "una" | "en" | "actualizacion" | "registro" |
                "correccion" | "perdon" | "rectificacion" | "fe" | "aclaracion" | "quiza" | "quizas" |
                "tal" | "posiblemente" | "acaso" | "segun" | "podria" | "mas" | "sin" | "ahora" |
                "actualmente" | "hoy" | "pintaron" | "antes" | "nunca" | "quien" | "donde" | "cual" | "que"
            )) {
                seen_title_main = 1;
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
            } else if matches!(norm.as_str(), "de" | "color" | "tono") {
                last_prep = 3;
                prep_dist = 1;
            } else if matches!(norm.as_str(), "el" | "la" | "los" | "las" | "un" | "una") {
                if prep_dist == 1 && (last_prep == 1 || last_prep == 2 || last_prep == 3) {
                    // Preserve preposition across determiner (e.g. "a la [oficina]", "en el [patio]")!
                    prep_dist = 2;
                } else {
                    last_prep = 4;
                    prep_dist = 1;
                }
            } else if matches!(norm.as_str(), "lo" | "le" | "se") {
                last_prep = 5;
                prep_dist = 1;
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

// ---------------------------------------------------------------------------
// Generic C-class LOBO Memory (exact Leave-One-Block-Out subtraction in O(1))
// ---------------------------------------------------------------------------

#[allow(dead_code)]
pub struct LoboMem<const C: usize> {
    pub n_schemas: usize,
    pub table: FastMap<u128, ([u32; C], [u32; C])>, // (counts, distinct_blocks)
    pub parts: Option<FastMap<(u128, usize), [u32; C]>>,
}

impl<const C: usize> LoboMem<C> {
    pub fn new(n_schemas: usize) -> Self {
        Self {
            n_schemas,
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

/// Fill 6 pure-integer LOBO evidence stats per schema for candidate class `cand`.
/// ZERO floating-point operations (uses exact fixed-point reciprocal).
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

// ---------------------------------------------------------------------------
// Stage A — Token-Level O(L) Role Tagger (9 roles, 18 LOBO schemas, 0 FLOPs)
// ---------------------------------------------------------------------------

pub const N_ROLES: usize = 9;
pub const ROLE_NONE: u8 = 0;
pub const ROLE_ACTOR: u8 = 1;
pub const ROLE_OBJECT: u8 = 2;
pub const ROLE_LOC_VAL: u8 = 3;
pub const ROLE_RECIPIENT: u8 = 4;
pub const ROLE_PRED: u8 = 5;
pub const ROLE_NEG: u8 = 6;
pub const ROLE_MOD: u8 = 7;
pub const ROLE_CORR: u8 = 8;

pub const N_ROLE_SCHEMAS: usize = 18;
pub const N_ROLE_EXTRA: usize = 7;
pub const N_ROLE_FEATS: usize = N_ROLE_EXTRA + N_ROLE_SCHEMAS * 6;

#[derive(Clone, Debug)]
pub struct AnnotatedSentence {
    pub block_id: usize,
    pub text: String,
    pub gold_roles: Vec<u8>, // 1-to-1 with tokenize_spanish(&text)
}

/// Closed-class Spanish grammatical function words & punctuation preserved literally in neighbor
/// context schemas; open-class content words are abstracted to shape + 2-char suffix so role
/// extraction generalizes cleanly across both UNSEEN entities and UNSEEN Spanish verbs!
fn is_closed_class_es(norm: &str) -> bool {
    matches!(
        norm,
        "el" | "la" | "los" | "las" | "un" | "una" | "unos" | "unas" |
        "a" | "al" | "en" | "de" | "del" | "hacia" | "hasta" | "con" | "sin" | "por" | "para" | "sobre" | "desde" |
        "lo" | "le" | "les" | "se" | "me" | "te" | "nos" |
        "y" | "o" | "que" | "ya" | "no" | "nunca" | "tampoco" |
        "es" | "son" | "era" | "color" | "tono" | "manos" | "realidad" | "principio" |
        "ahora" | "hoy" | "alli" | "consigo" | "momento" | "este" | "esta" |
        "quiza" | "quizas" | "tal" | "vez" | "posiblemente" | "correccion" | "perdon" | "rectificacion"
    )
}

fn ctx_repr(tok: &Token) -> String {
    if tok.shape == 0 {
        return tok.raw.clone();
    }
    if is_closed_class_es(&tok.norm) {
        return tok.norm.clone();
    }
    let suf = suffix_chars(&tok.lower, 1).unwrap_or(&tok.lower);
    format!("<W:{}>", suf)
}

fn token_schema_keys(toks: &[Token], i: usize) -> [Option<u128>; N_ROLE_SCHEMAS] {
    let t = &toks[i];
    let p1 = if i >= 1 { Some(&toks[i - 1]) } else { None };
    let p2 = if i >= 2 { Some(&toks[i - 2]) } else { None };
    let n1 = if i + 1 < toks.len() { Some(&toks[i + 1]) } else { None };
    let n2 = if i + 2 < toks.len() { Some(&toks[i + 2]) } else { None };

    let p1_s = p1.map(ctx_repr).unwrap_or_else(|| "<BOS>".into());
    let p2_s = p2.map(ctx_repr).unwrap_or_else(|| "<BOS2>".into());
    let n1_s = n1.map(ctx_repr).unwrap_or_else(|| "<EOS>".into());
    let n2_s = n2.map(ctx_repr).unwrap_or_else(|| "<EOS2>".into());
    let p1_l = p1_s.as_str();
    let p2_l = p2_s.as_str();
    let n1_l = n1_s.as_str();
    let n2_l = n2_s.as_str();
    let p2_sh = p2.map(|x| x.shape).unwrap_or(9);
    let n2_sh = n2.map(|x| x.shape).unwrap_or(9);

    let mut keys = [None; N_ROLE_SCHEMAS];
    // 0: normalized surface word + clause depth + intro flag
    keys[0] = Some(hash_key_128(1, t.norm.as_bytes(), &[t.in_sub, t.in_intro]));
    // 1: shape + clause depth + intro flag
    keys[1] = Some(hash_key_128(2, &[t.shape, t.in_sub, t.in_intro], &[]));
    // 2: suffix-3 (accent-aware lower) + clause depth
    keys[2] = suffix_chars(&t.lower, 3).map(|s| hash_key_128(3, s.as_bytes(), &[t.in_sub, t.in_intro]));
    // 3: suffix-2 (accent-aware lower) + clause depth
    keys[3] = suffix_chars(&t.lower, 2).map(|s| hash_key_128(4, s.as_bytes(), &[t.in_sub, t.in_intro]));
    // 4: prev1 + current shape + clause depth
    keys[4] = Some(hash_key_128(5, p1_l.as_bytes(), &[t.shape, t.in_sub, t.in_intro]));
    // 5: prev2 + prev1 bigram
    keys[5] = Some(hash_key_128(6, p2_l.as_bytes(), p1_l.as_bytes()));
    // 6: next1 + current shape + clause depth
    keys[6] = Some(hash_key_128(7, n1_l.as_bytes(), &[t.shape, t.in_sub, t.in_intro]));
    // 7: next1 + next2 bigram
    keys[7] = Some(hash_key_128(8, n1_l.as_bytes(), n2_l.as_bytes()));
    // 8: circumfix prev1 + next1
    keys[8] = Some(hash_key_128(9, p1_l.as_bytes(), n1_l.as_bytes()));
    // 9: prep_ctx + shape + in_sub + in_intro
    keys[9] = Some(hash_key_128(10, &[t.prep_ctx, t.shape, t.in_sub, t.in_intro], &[]));
    // 10: pos_q + shape + in_sub + has_title_before
    keys[10] = Some(hash_key_128(11, &[t.pos_q, t.shape, t.in_sub, t.has_title_before, t.in_intro], &[]));
    // 11: prev1 suffix-2 + current shape + in_sub
    keys[11] = p1
        .and_then(|x| suffix_chars(&x.lower, 2))
        .map(|s| hash_key_128(12, s.as_bytes(), &[t.shape, t.in_sub, t.in_intro]));
    // 12: current shape + next1 suffix-2 + in_sub
    keys[12] = n1
        .and_then(|x| suffix_chars(&x.lower, 2))
        .map(|s| hash_key_128(13, s.as_bytes(), &[t.shape, t.in_sub, t.in_intro]));
    // 13: prev1 + current suffix-2
    keys[13] = suffix_chars(&t.lower, 2).map(|s| hash_key_128(14, p1_l.as_bytes(), s.as_bytes()));
    // 14: prev2_shape + prev1 + shape
    keys[14] = Some(hash_key_128(15, p1_l.as_bytes(), &[p2_sh, t.shape, t.in_sub, t.in_intro]));
    // 15: shape + next1 + next2_shape
    keys[15] = Some(hash_key_128(16, n1_l.as_bytes(), &[t.shape, n2_sh, t.in_sub, t.in_intro]));
    // 16: has_title_before + prep_ctx + shape + in_sub
    keys[16] = Some(hash_key_128(17, &[t.has_title_before, t.prep_ctx, t.shape, t.in_sub, t.in_intro], &[]));
    // 17: clause_has_lo + pos_q + shape + prep_ctx
    keys[17] = Some(hash_key_128(18, &[t.clause_has_lo, t.pos_q, t.shape, t.prep_ctx, t.in_intro], &[]));
    keys
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct TokenTag {
    pub best_role: u8,
    pub second_role: u8,
    pub margin: u64,
    pub scores: [u64; N_ROLES],
}

pub struct RoleTagger07 {
    pub mem: LoboMem<N_ROLES>,
    pub forests: Vec<Vec<ObliviousTree>>, // length N_ROLES
}

impl RoleTagger07 {
    /// Train Stage A strictly with exact Leave-One-Block-Out over disjoint paraphrase families (`block_id`).
    pub fn train(samples: &[AnnotatedSentence], n_trees: usize, depth: usize, seed: u64) -> Self {
        let mut mem = LoboMem::<N_ROLES>::new(N_ROLE_SCHEMAS);
        let mut tokenized: Vec<(usize, Vec<Token>, Vec<u8>)> = Vec::with_capacity(samples.len());
        let mut total_toks = 0usize;

        for s in samples {
            let toks = tokenize_spanish(&s.text);
            assert_eq!(
                toks.len(),
                s.gold_roles.len(),
                "Role alignment mismatch on sentence: {}",
                s.text
            );
            for (i, &lbl) in s.gold_roles.iter().enumerate() {
                let keys = token_schema_keys(&toks, i);
                mem.learn_keys(&keys, lbl as usize, s.block_id);
            }
            total_toks += toks.len();
            tokenized.push((s.block_id, toks, s.gold_roles.clone()));
        }

        // Generate exact LOBO feature matrices for each of the 9 role forests!
        let mut x_per_role: Vec<Vec<u8>> = (0..N_ROLES)
            .map(|_| Vec::with_capacity(total_toks * N_ROLE_FEATS))
            .collect();
        let mut y_per_role: Vec<Vec<u8>> = (0..N_ROLES)
            .map(|_| Vec::with_capacity(total_toks))
            .collect();
        let mut rec_buf = [([0u32; N_ROLES], [0u32; N_ROLES]); N_ROLE_SCHEMAS];
        let mut row_buf = [0u8; N_ROLE_FEATS];

        for (blk, toks, roles) in &tokenized {
            for (i, &gold) in roles.iter().enumerate() {
                let keys = token_schema_keys(toks, i);
                // EXACT LOBO: omit entire paraphrase family `blk`!
                mem.read_records(&keys, Some(*blk), &mut rec_buf);
                let t = &toks[i];
                let extra = [
                    t.shape,
                    t.in_sub,
                    t.in_intro,
                    t.prep_ctx,
                    t.pos_q,
                    t.has_title_before,
                    t.clause_has_lo,
                ];
                for c in 0..N_ROLES {
                    fill_lobo_stats(&rec_buf, c, &extra, &mut row_buf);
                    x_per_role[c].extend_from_slice(&row_buf);
                    y_per_role[c].push(if gold as usize == c { 1 } else { 0 });
                }
            }
        }

        mem.freeze();

        let mut forests = Vec::with_capacity(N_ROLES);
        for c in 0..N_ROLES {
            let trees = train_oblivious_forest(
                &x_per_role[c],
                &y_per_role[c],
                total_toks,
                N_ROLE_FEATS,
                1,
                n_trees,
                depth,
                5,
                84,
                seed + (c as u64) * 1009,
            );
            forests.push(trees);
        }

        Self { mem, forests }
    }

    /// Pure-integer `0-FLOPs` O(L) role tagging of any Spanish sentence.
    pub fn tag_tokens(&self, toks: &[Token]) -> Vec<TokenTag> {
        let mut rec_buf = [([0u32; N_ROLES], [0u32; N_ROLES]); N_ROLE_SCHEMAS];
        let mut row_buf = [0u8; N_ROLE_FEATS];
        let mut out = Vec::with_capacity(toks.len());

        for i in 0..toks.len() {
            let keys = token_schema_keys(toks, i);
            self.mem.read_records(&keys, None, &mut rec_buf);
            let t = &toks[i];
            let extra = [
                t.shape,
                t.in_sub,
                t.in_intro,
                t.prep_ctx,
                t.pos_q,
                t.has_title_before,
                t.clause_has_lo,
            ];
            let mut scores = [0u64; N_ROLES];
            let mut best_r = 0usize;
            let mut best_s = 0u64;
            let mut sec_r = 1usize;
            let mut sec_s = 0u64;
            for c in 0..N_ROLES {
                fill_lobo_stats(&rec_buf, c, &extra, &mut row_buf);
                let sc = forest_score_int(&self.forests[c], &row_buf);
                scores[c] = sc;
                if sc > best_s {
                    sec_s = best_s;
                    sec_r = best_r;
                    best_s = sc;
                    best_r = c;
                } else if sc > sec_s {
                    sec_s = sc;
                    sec_r = c;
                }
            }
            out.push(TokenTag {
                best_role: best_r as u8,
                second_role: sec_r as u8,
                margin: best_s.saturating_sub(sec_s),
                scores,
            });
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Extracted Sentence Frame & O(L) Event Assembler
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ParsedFrame {
    pub pred_sig: String,
    pub core_verb: String,
    pub actor: Option<String>,
    pub object: Option<String>,
    pub loc_val: Option<String>,
    pub recipient: Option<String>,
    pub has_neg: bool,
    pub has_mod: bool,
    pub has_corr: bool,
    pub retro_first: bool,
    pub rel_hint: RelType,
    pub min_margin: u64,
    pub lowest_tok_idx: usize,
}

fn is_first_time_word(norm: &str) -> bool {
    matches!(norm, "principio" | "inicialmente" | "primer" | "primero" | "originalmente" | "inicio")
}

fn is_color_marker(norm: &str) -> bool {
    matches!(norm, "color" | "tono" | "pintaron" | "luce" | "tonalidad")
}

fn is_city_verb(norm: &str) -> bool {
    matches!(norm, "vive" | "vivia" | "vivio" | "reside" | "residia" | "habita" | "instalo" | "permanece" | "viva")
}

pub fn assemble_frame(toks: &[Token], roles: &[u8], tags: &[TokenTag]) -> ParsedFrame {
    let mut actor: Option<(u64, String)> = None;
    let mut object: Option<(u64, String)> = None;
    let mut loc_val: Option<(u64, String)> = None;
    let mut recipient: Option<(u64, String)> = None;
    let mut best_pred: Option<(u64, String)> = None;
    let mut pred_words: Vec<String> = Vec::new();
    let mut has_neg = false;
    let mut has_mod = false;
    let mut has_corr = false;
    let mut retro_first = false;
    let mut has_color_cue = false;
    let mut min_margin = u64::MAX;
    let mut lowest_tok_idx = 0usize;

    for (i, tok) in toks.iter().enumerate() {
        if tok.in_sub == 0 {
            if is_color_marker(&tok.norm) {
                has_color_cue = true;
            }
            if is_first_time_word(&tok.norm) {
                retro_first = true;
            }
        }
        let r = roles[i];
        if r != ROLE_NONE && tags[i].margin < min_margin {
            min_margin = tags[i].margin;
            lowest_tok_idx = i;
        }
        let sc = tags[i].scores[r as usize];
        match r {
            ROLE_ACTOR if tok.in_intro == 0 => {
                if actor.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                    actor = Some((sc, tok.raw.clone()));
                }
            }
            ROLE_OBJECT if tok.in_intro == 0 => {
                if object.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                    object = Some((sc, tok.raw.clone()));
                }
            }
            ROLE_LOC_VAL if tok.in_intro == 0 => {
                if loc_val.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                    loc_val = Some((sc, tok.raw.clone()));
                }
            }
            ROLE_RECIPIENT if tok.in_intro == 0 => {
                if recipient.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                    recipient = Some((sc, tok.raw.clone()));
                }
            }
            ROLE_PRED if tok.in_intro == 0 => {
                pred_words.push(tok.norm.clone());
                if best_pred.as_ref().map(|x| sc > x.0).unwrap_or(true) {
                    best_pred = Some((sc, tok.norm.clone()));
                }
            }
            ROLE_NEG => has_neg = true,
            ROLE_MOD => has_mod = true,
            ROLE_CORR => has_corr = true,
            _ => {}
        }
    }

    if min_margin == u64::MAX {
        min_margin = 0;
    }

    let actor = actor.map(|x| x.1);
    let object = object.map(|x| x.1);
    let loc_val = loc_val.map(|x| x.1);
    let recipient = recipient.map(|x| x.1);
    let core_verb = best_pred.map(|x| x.1).unwrap_or_else(|| "<no_pred>".to_string());

    // Infer semantic relation hint from argument frame & grammatical cues (zero entity lists!)
    let rel_hint = if has_color_cue || (object.is_some() && loc_val.is_some() && actor.is_none() && recipient.is_none()) {
        RelType::Color
    } else if pred_words.iter().any(|w| is_city_verb(w)) {
        RelType::City
    } else if object.is_some() && (actor.is_some() || recipient.is_some()) {
        RelType::Owner
    } else if actor.is_some() && loc_val.is_some() {
        RelType::Location
    } else {
        RelType::Location
    };

    let frame_code = format!(
        "{}|a{}o{}l{}r{}",
        core_verb,
        actor.is_some() as u8,
        object.is_some() as u8,
        loc_val.is_some() as u8,
        recipient.is_some() as u8
    );

    ParsedFrame {
        pred_sig: frame_code,
        core_verb,
        actor,
        object,
        loc_val,
        recipient,
        has_neg,
        has_mod,
        has_corr,
        retro_first: has_corr && retro_first,
        rel_hint,
        min_margin,
        lowest_tok_idx,
    }
}

/// Convert a `ParsedFrame` + induced `WorldOp` into an executable `Event`.
pub fn frame_to_event(frame: &ParsedFrame, induced_op: WorldOp, turn_id: u32, source_id: u32) -> Event {
    // Handle modifiers orthogonally (NegateRevoke, RetroCorrect, TentativeModal)
    if frame.has_mod {
        let (e1, e2, rel) = frame_entity_value(frame);
        return Event {
            turn_id,
            source_id,
            op: WorldOp::TentativeModal,
            arg1: e1,
            arg2: e2,
            arg3: None,
            rel_type: rel,
            polarity: Polarity::Positive,
            modality: Modality::Tentative,
            retro_first: false,
        };
    }
    if frame.has_neg {
        let (e1, e2, rel) = frame_entity_value(frame);
        return Event {
            turn_id,
            source_id,
            op: WorldOp::NegateRevoke,
            arg1: e1,
            arg2: e2,
            arg3: None,
            rel_type: rel,
            polarity: Polarity::Negative,
            modality: Modality::Certain,
            retro_first: false,
        };
    }
    if frame.has_corr {
        let (e1, e2, rel) = frame_entity_value(frame);
        return Event {
            turn_id,
            source_id,
            op: WorldOp::RetroCorrect,
            arg1: e1,
            arg2: e2,
            arg3: None,
            rel_type: rel,
            polarity: Polarity::Positive,
            modality: Modality::Certain,
            retro_first: frame.retro_first,
        };
    }

    match induced_op {
        WorldOp::Skip => Event::simple(turn_id, source_id, WorldOp::Skip, "", "", frame.rel_hint),
        WorldOp::Transfer => {
            if let (Some(s), Some(o), Some(r)) = (&frame.actor, &frame.object, &frame.recipient) {
                Event::transfer3(turn_id, source_id, s.clone(), o.clone(), r.clone())
            } else if let (Some(o), Some(r)) = (&frame.object, frame.recipient.as_ref().or(frame.actor.as_ref())) {
                Event::simple(turn_id, source_id, WorldOp::Transfer, o.clone(), r.clone(), RelType::Owner)
            } else {
                Event::simple(turn_id, source_id, WorldOp::Skip, "", "", RelType::Owner)
            }
        }
        WorldOp::MoveFollow => {
            let a = frame.actor.clone().unwrap_or_default();
            let l = frame.loc_val.clone().or_else(|| frame.recipient.clone()).unwrap_or_default();
            Event::simple(turn_id, source_id, WorldOp::MoveFollow, a, l, RelType::Location)
        }
        WorldOp::PickUp => {
            let a = frame.actor.clone().or_else(|| frame.recipient.clone()).unwrap_or_default();
            let o = frame.object.clone().unwrap_or_default();
            Event::simple(turn_id, source_id, WorldOp::PickUp, a, o, RelType::Owner)
        }
        WorldOp::DropFreeze => {
            let a = frame.actor.clone().or_else(|| frame.recipient.clone()).unwrap_or_default();
            let o = frame.object.clone().unwrap_or_default();
            Event::simple(turn_id, source_id, WorldOp::DropFreeze, a, o, RelType::Owner)
        }
        WorldOp::SetFact | WorldOp::RetroCorrect | WorldOp::NegateRevoke | WorldOp::TentativeModal => {
            let (e1, e2, rel) = frame_entity_value(frame);
            Event::simple(turn_id, source_id, induced_op, e1, e2, rel)
        }
    }
}

fn frame_entity_value(frame: &ParsedFrame) -> (String, String, RelType) {
    match frame.rel_hint {
        RelType::Owner => {
            let obj = frame.object.clone().unwrap_or_default();
            let holder = frame
                .recipient
                .clone()
                .or_else(|| frame.actor.clone())
                .unwrap_or_default();
            (obj, holder, RelType::Owner)
        }
        RelType::Color => {
            let obj = frame.object.clone().unwrap_or_default();
            let col = frame.loc_val.clone().unwrap_or_default();
            (obj, col, RelType::Color)
        }
        RelType::City => {
            let person = frame.actor.clone().unwrap_or_default();
            let city = frame.loc_val.clone().unwrap_or_default();
            (person, city, RelType::City)
        }
        RelType::Location => {
            let person = frame.actor.clone().unwrap_or_default();
            let loc = frame.loc_val.clone().unwrap_or_default();
            (person, loc, RelType::Location)
        }
    }
}

// ---------------------------------------------------------------------------
// Stage B — Indexed Consequence-Driven Predicate Induction (ZERO support IDs!)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SpanishStoryQA {
    pub sentences: Vec<String>,
    pub queries: Vec<(Query, Option<String>)>, // gold query + gold answer (ONLY used during training induction!)
}

#[derive(Clone, Debug)]
pub struct SpanishInductionReport {
    pub pred_ops: FastMap<String, WorldOp>,
    pub verb_fallback_ops: FastMap<String, WorldOp>,
    pub indexed_story_evals: usize,
    pub naive_story_evals: usize,
    pub train_correct: usize,
    pub train_total: usize,
}

fn eval_frames_on_stories(
    story_frames: &[Vec<ParsedFrame>],
    stories: &[SpanishStoryQA],
    indices: &[usize],
    pred_ops: &FastMap<String, WorldOp>,
) -> (usize, usize) {
    let mut correct = 0usize;
    let mut total = 0usize;
    for &si in indices {
        let mut w = WorldState::new();
        for (ti, fr) in story_frames[si].iter().enumerate() {
            let op = pred_ops.get(&fr.pred_sig).copied().unwrap_or(WorldOp::Skip);
            let ev = frame_to_event(fr, op, (ti + 1) as u32, (ti + 1) as u32);
            w.apply(&ev);
        }
        for (q, gold) in &stories[si].queries {
            total += 1;
            let got = w.query(q).norm_value;
            let exp = gold.as_ref().map(|g| norm_key(g));
            if got == exp {
                correct += 1;
            }
        }
    }
    (correct, total)
}

/// Induce `pred_sig -> WorldOp` purely from story Q&A consequences using an inverted index
/// (`pred_sig -> affected story IDs`, capped at `max_stories_per_pred`) to avoid O(N^2) rescans.
pub fn induce_spanish_predicates_indexed(
    tagger: &RoleTagger07,
    stories: &[SpanishStoryQA],
    max_stories_per_pred: usize,
) -> SpanishInductionReport {
    let mut story_frames: Vec<Vec<ParsedFrame>> = Vec::with_capacity(stories.len());
    let mut pred_set: BTreeSet<String> = BTreeSet::new();
    let mut pred_to_stories: FastMap<String, Vec<usize>> = FastMap::default();

    for (si, st) in stories.iter().enumerate() {
        let mut frames = Vec::with_capacity(st.sentences.len());
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for sent in &st.sentences {
            let toks = tokenize_spanish(sent);
            let tags = tagger.tag_tokens(&toks);
            let roles: Vec<u8> = tags.iter().map(|t| t.best_role).collect();
            let fr = assemble_frame(&toks, &roles, &tags);
            if !fr.has_neg && !fr.has_mod && !fr.has_corr && fr.core_verb != "<no_pred>" {
                pred_set.insert(fr.pred_sig.clone());
                if seen.insert(fr.pred_sig.clone()) {
                    let v = pred_to_stories.entry(fr.pred_sig.clone()).or_default();
                    if v.len() < max_stories_per_pred {
                        v.push(si);
                    }
                }
            }
            frames.push(fr);
        }
        story_frames.push(frames);
    }

    let preds: Vec<String> = pred_set.into_iter().collect();
    let mut pred_ops: FastMap<String, WorldOp> = FastMap::default();
    for p in &preds {
        pred_ops.insert(p.clone(), WorldOp::Skip);
    }

    let sweeps = 3usize;
    let mut indexed_story_evals = 0usize;
    let naive_story_evals = sweeps * preds.len() * SPANISH_ACTION_OPS.len() * stories.len();

    for _ in 0..sweeps {
        for p in &preds {
            let cur = pred_ops[p];
            let mut choices = vec![cur];
            for &op in &SPANISH_ACTION_OPS {
                if op != cur {
                    choices.push(op);
                }
            }
            let affected = &pred_to_stories[p];
            let mut best_op = cur;
            let mut best_sc = 0usize;
            for (ci, &op) in choices.iter().enumerate() {
                pred_ops.insert(p.clone(), op);
                let (c, _) = eval_frames_on_stories(&story_frames, stories, affected, &pred_ops);
                indexed_story_evals += affected.len();
                if ci == 0 || c > best_sc {
                    best_sc = c;
                    best_op = op;
                }
            }
            pred_ops.insert(p.clone(), best_op);
        }
    }

    // Weight core-verb fallback votes by how many training stories each signature covered!
    let mut verb_votes: FastMap<String, Vec<(WorldOp, usize)>> = FastMap::default();
    for (sig, &op) in &pred_ops {
        if let Some((verb, _)) = sig.split_once('|') {
            if op != WorldOp::Skip {
                let w = pred_to_stories.get(sig).map(|v| v.len()).unwrap_or(1);
                verb_votes.entry(verb.to_string()).or_default().push((op, w));
            }
        }
    }
    let mut verb_fallback_ops: FastMap<String, WorldOp> = FastMap::default();
    for (v, ops) in verb_votes {
        let mut best_op = ops[0].0;
        let mut best_w = 0usize;
        for &cand in &SPANISH_ACTION_OPS {
            let w: usize = ops.iter().filter(|&&(o, _)| o == cand).map(|&(_, wt)| wt).sum();
            if w > best_w {
                best_w = w;
                best_op = cand;
            }
        }
        verb_fallback_ops.insert(v, best_op);
    }

    let all_idx: Vec<usize> = (0..stories.len()).collect();
    let (train_correct, train_total) = eval_frames_on_stories(&story_frames, stories, &all_idx, &pred_ops);

    SpanishInductionReport {
        pred_ops,
        verb_fallback_ops,
        indexed_story_evals,
        naive_story_evals,
        train_correct,
        train_total,
    }
}

// ---------------------------------------------------------------------------
// Stage C — Pure-Integer `0-FLOPs` LOBO Question Parser
// ---------------------------------------------------------------------------

pub const N_QKIND: usize = 3; // 0=Now, 1=First, 2=Before
pub const N_QREL: usize = 4;  // 0=Owner, 1=Location, 2=Color, 3=City
pub const N_QROLE: usize = 3; // 0=NONE, 1=TARGET_ENTITY, 2=REF_VALUE

const N_QCLS_SCHEMAS: usize = 12;
const N_QCLS_FEATS: usize = 4 + N_QCLS_SCHEMAS * 6;
const N_QTOK_SCHEMAS: usize = 12;
const N_QTOK_FEATS: usize = 4 + N_QTOK_SCHEMAS * 6;

#[derive(Clone, Debug)]
pub struct AnnotatedQuestion {
    pub block_id: usize,
    pub text: String,
    pub gold_kind: u8,
    pub gold_rel: u8,
    pub gold_tok_roles: Vec<u8>, // 0=NONE, 1=TARGET_ENTITY, 2=REF_VALUE
}

fn question_cls_keys(toks: &[Token]) -> [Option<u128>; N_QCLS_SCHEMAS] {
    let words: Vec<&Token> = toks.iter().filter(|t| t.shape != 0).collect();
    let mut keys = [None; N_QCLS_SCHEMAS];
    // Extract positional/structural lexical cues from question tokens (entity-agnostic!)
    if let Some(w0) = words.first() {
        keys[0] = Some(hash_key_128(101, w0.norm.as_bytes(), &[]));
    }
    if words.len() >= 2 {
        keys[1] = Some(hash_key_128(102, words[1].norm.as_bytes(), &[]));
        keys[2] = Some(hash_key_128(103, words[0].norm.as_bytes(), words[1].norm.as_bytes()));
    }
    if words.len() >= 3 {
        keys[3] = Some(hash_key_128(104, words[2].norm.as_bytes(), &[]));
    }
    if let Some(wl) = words.last() {
        keys[4] = Some(hash_key_128(105, wl.norm.as_bytes(), &[]));
        keys[5] = suffix_chars(&wl.lower, 3).map(|s| hash_key_128(106, s.as_bytes(), &[]));
    }
    if words.len() >= 2 {
        let w2 = words[words.len() - 2];
        keys[6] = Some(hash_key_128(107, w2.norm.as_bytes(), &[]));
    }
    // Scan for closed-class interrogative, temporal, and relational indicator words/suffixes!
    let mut temporal_sig = 0u8;
    let mut rel_sig = 0u8;
    let mut verb_suf_sig: Option<&str> = None;
    let mut has_antes = 0u8;
    let mut has_first_word = 0u8;
    for w in &words {
        if matches!(w.norm.as_str(), "antes" | "previa" | "previo" | "previamente" | "anterior") {
            has_antes = 1;
            temporal_sig = 2;
        } else if matches!(w.norm.as_str(), "primer" | "primero" | "principio" | "inicio" | "inicialmente" | "originalmente" | "original") {
            has_first_word = 1;
            temporal_sig = 1;
        } else if matches!(w.norm.as_str(), "ahora" | "actual" | "actualmente" | "hoy" | "momento") {
            if temporal_sig == 0 { temporal_sig = 3; }
        }
        if matches!(w.norm.as_str(), "quien" | "manos" | "tiene" | "tenia" | "poseia" | "posee" | "titular") {
            rel_sig = 1;
        } else if matches!(w.norm.as_str(), "color" | "tono" | "tonalidad") {
            rel_sig = 3;
        } else if matches!(w.norm.as_str(), "vive" | "vivia" | "reside" | "residia" | "ciudad" | "localidad") {
            rel_sig = 4;
        } else if matches!(w.norm.as_str(), "donde" | "ubicacion" | "lugar" | "estaba" | "esta" | "estuvo" | "hallaba" | "encuentra") && rel_sig == 0 {
            rel_sig = 2;
        }
        if let Some(s3) = suffix_chars(&w.lower, 3) {
            if matches!(s3, "aba" | "ía" | "uvo" | "era") {
                verb_suf_sig = Some(s3);
            }
        }
    }
    keys[7] = Some(hash_key_128(108, &[temporal_sig, has_antes, has_first_word], &[]));
    keys[8] = Some(hash_key_128(109, &[rel_sig], &[]));
    keys[9] = verb_suf_sig.map(|s| hash_key_128(110, s.as_bytes(), &[has_antes, has_first_word]));
    // First interrogative word anywhere in question (handles fronted "Antes de llegar a L, ¿dónde...")
    let wh = words
        .iter()
        .find(|w| matches!(w.norm.as_str(), "quien" | "donde" | "cual" | "que"))
        .map(|w| w.norm.as_str())
        .unwrap_or("<none>");
    keys[10] = Some(hash_key_128(111, wh.as_bytes(), &[rel_sig]));
    keys[11] = Some(hash_key_128(112, wh.as_bytes(), &[temporal_sig]));
    keys
}

fn is_question_function_word(norm: &str) -> u8 {
    matches!(
        norm,
        "quien" | "donde" | "cual" | "que" | "ahora" | "actualmente" | "hoy" | "antes" | "llegar" |
        "principio" | "inicio" | "inicialmente" | "originalmente" | "primer" | "registro" | "segun" |
        "ubicacion" | "lugar" | "ciudad" | "localidad" | "color" | "tono" | "manos" | "actual" |
        "original" | "inmediatamente" | "previa" | "registrado" | "encuentra" | "hallaba" |
        "estaba" | "estuvo" | "esta" | "tiene" | "tenia" | "poseia" | "vive" | "vivia" | "reside" |
        "presenta" | "era" | "fue" | "es" | "ir" | "el" | "la" | "los" | "las" | "de" | "del" | "a" | "al" | "en" | "se" |
        "momento" | "este" | "pasar" | "por" | "entrar" | "sitio" | "guarda" | "posee" | "quedo" | "residia"
    ) as u8
}

fn question_tok_keys(toks: &[Token], i: usize) -> [Option<u128>; N_QTOK_SCHEMAS] {
    let t = &toks[i];
    let p1 = if i >= 1 { toks[i - 1].norm.as_str() } else { "<BOS>" };
    let p2 = if i >= 2 { toks[i - 2].norm.as_str() } else { "<BOS2>" };
    let n1 = if i + 1 < toks.len() { toks[i + 1].norm.as_str() } else { "<EOS>" };
    let n2 = if i + 2 < toks.len() { toks[i + 2].norm.as_str() } else { "<EOS2>" };
    let n_toks = toks.len().max(1);
    let pos_q = ((i * 4) / n_toks).min(3) as u8;
    // Causal register: did "antes" / "previa" appear within 5 tokens to the left (without crossing '?' or ',')?
    let mut after_before_cue = 0u8;
    let start = i.saturating_sub(5);
    for j in start..i {
        if matches!(toks[j].raw.as_str(), "," | "¿" | "?") {
            after_before_cue = 0;
        }
        if matches!(toks[j].norm.as_str(), "antes" | "previa" | "previo" | "previamente") {
            after_before_cue = 1;
        }
    }
    let is_qword = is_question_function_word(&t.norm);

    let mut keys = [None; N_QTOK_SCHEMAS];
    keys[0] = Some(hash_key_128(201, t.norm.as_bytes(), &[after_before_cue]));
    keys[1] = Some(hash_key_128(202, &[t.shape, is_qword, after_before_cue], &[]));
    keys[2] = Some(hash_key_128(203, p1.as_bytes(), &[t.shape, is_qword]));
    keys[3] = Some(hash_key_128(204, p2.as_bytes(), p1.as_bytes()));
    keys[4] = Some(hash_key_128(205, n1.as_bytes(), &[t.shape, is_qword]));
    keys[5] = Some(hash_key_128(206, p1.as_bytes(), n1.as_bytes()));
    keys[6] = Some(hash_key_128(207, &[t.prep_ctx, t.shape, after_before_cue, is_qword], &[]));
    keys[7] = Some(hash_key_128(208, &[pos_q, t.shape, after_before_cue, is_qword], &[]));
    keys[8] = suffix_chars(&t.lower, 2).map(|s| hash_key_128(209, s.as_bytes(), &[t.shape, is_qword]));
    keys[9] = Some(hash_key_128(210, n1.as_bytes(), n2.as_bytes()));
    keys[10] = Some(hash_key_128(211, &[after_before_cue, t.prep_ctx, is_qword], &[]));
    keys[11] = Some(hash_key_128(212, p1.as_bytes(), &[after_before_cue, t.shape]));
    keys
}

pub struct QuestionParser07 {
    pub kind_mem: LoboMem<N_QKIND>,
    pub kind_forests: Vec<Vec<ObliviousTree>>,
    pub rel_mem: LoboMem<N_QREL>,
    pub rel_forests: Vec<Vec<ObliviousTree>>,
    pub tok_mem: LoboMem<N_QROLE>,
    pub tok_forests: Vec<Vec<ObliviousTree>>,
}

impl QuestionParser07 {
    pub fn train(samples: &[AnnotatedQuestion], n_trees: usize, depth: usize, seed: u64) -> Self {
        let mut kind_mem = LoboMem::<N_QKIND>::new(N_QCLS_SCHEMAS);
        let mut rel_mem = LoboMem::<N_QREL>::new(N_QCLS_SCHEMAS);
        let mut tok_mem = LoboMem::<N_QROLE>::new(N_QTOK_SCHEMAS);

        let mut parsed: Vec<(&AnnotatedQuestion, Vec<Token>)> = Vec::with_capacity(samples.len());
        let mut tot_toks = 0usize;
        for q in samples {
            let toks = tokenize_spanish(&q.text);
            assert_eq!(toks.len(), q.gold_tok_roles.len(), "Question role mismatch: {}", q.text);
            let ckeys = question_cls_keys(&toks);
            kind_mem.learn_keys(&ckeys, q.gold_kind as usize, q.block_id);
            rel_mem.learn_keys(&ckeys, q.gold_rel as usize, q.block_id);
            for (i, &r) in q.gold_tok_roles.iter().enumerate() {
                let tkeys = question_tok_keys(&toks, i);
                tok_mem.learn_keys(&tkeys, r as usize, q.block_id);
            }
            tot_toks += toks.len();
            parsed.push((q, toks));
        }

        let mut xk = vec![Vec::with_capacity(samples.len() * N_QCLS_FEATS); N_QKIND];
        let mut yk = vec![Vec::with_capacity(samples.len()); N_QKIND];
        let mut xr = vec![Vec::with_capacity(samples.len() * N_QCLS_FEATS); N_QREL];
        let mut yr = vec![Vec::with_capacity(samples.len()); N_QREL];
        let mut xt = vec![Vec::with_capacity(tot_toks * N_QTOK_FEATS); N_QROLE];
        let mut yt = vec![Vec::with_capacity(tot_toks); N_QROLE];

        let mut rk_buf = [([0u32; N_QKIND], [0u32; N_QKIND]); N_QCLS_SCHEMAS];
        let mut rr_buf = [([0u32; N_QREL], [0u32; N_QREL]); N_QCLS_SCHEMAS];
        let mut rt_buf = [([0u32; N_QROLE], [0u32; N_QROLE]); N_QTOK_SCHEMAS];
        let mut c_row = [0u8; N_QCLS_FEATS];
        let mut t_row = [0u8; N_QTOK_FEATS];

        for (q, toks) in &parsed {
            let ckeys = question_cls_keys(toks);
            let extra_c = [toks.len().min(32) as u8, 0, 0, 0];
            kind_mem.read_records(&ckeys, Some(q.block_id), &mut rk_buf);
            for c in 0..N_QKIND {
                fill_lobo_stats(&rk_buf, c, &extra_c, &mut c_row);
                xk[c].extend_from_slice(&c_row);
                yk[c].push(if q.gold_kind as usize == c { 1 } else { 0 });
            }
            rel_mem.read_records(&ckeys, Some(q.block_id), &mut rr_buf);
            for c in 0..N_QREL {
                fill_lobo_stats(&rr_buf, c, &extra_c, &mut c_row);
                xr[c].extend_from_slice(&c_row);
                yr[c].push(if q.gold_rel as usize == c { 1 } else { 0 });
            }
            for (i, &gr) in q.gold_tok_roles.iter().enumerate() {
                let tkeys = question_tok_keys(toks, i);
                tok_mem.read_records(&tkeys, Some(q.block_id), &mut rt_buf);
                let extra_t = [toks[i].shape, toks[i].prep_ctx, toks[i].pos_q, is_question_function_word(&toks[i].norm)];
                for c in 0..N_QROLE {
                    fill_lobo_stats(&rt_buf, c, &extra_t, &mut t_row);
                    xt[c].extend_from_slice(&t_row);
                    yt[c].push(if gr as usize == c { 1 } else { 0 });
                }
            }
        }

        kind_mem.freeze();
        rel_mem.freeze();
        tok_mem.freeze();

        let kind_forests: Vec<_> = (0..N_QKIND)
            .map(|c| train_oblivious_forest(&xk[c], &yk[c], samples.len(), N_QCLS_FEATS, 1, n_trees, depth, 4, 40, seed + 100 + c as u64))
            .collect();
        let rel_forests: Vec<_> = (0..N_QREL)
            .map(|c| train_oblivious_forest(&xr[c], &yr[c], samples.len(), N_QCLS_FEATS, 1, n_trees, depth, 4, 40, seed + 200 + c as u64))
            .collect();
        let tok_forests: Vec<_> = (0..N_QROLE)
            .map(|c| train_oblivious_forest(&xt[c], &yt[c], tot_toks, N_QTOK_FEATS, 1, n_trees, depth, 4, 40, seed + 300 + c as u64))
            .collect();

        Self {
            kind_mem,
            kind_forests,
            rel_mem,
            rel_forests,
            tok_mem,
            tok_forests,
        }
    }

    /// Pure-integer `0-FLOPs` Spanish question parser.
    pub fn parse(&self, text: &str) -> Query {
        let toks = tokenize_spanish(text);
        let ckeys = question_cls_keys(&toks);
        let extra_c = [toks.len().min(32) as u8, 0, 0, 0];
        let mut c_row = [0u8; N_QCLS_FEATS];

        let mut rk_buf = [([0u32; N_QKIND], [0u32; N_QKIND]); N_QCLS_SCHEMAS];
        self.kind_mem.read_records(&ckeys, None, &mut rk_buf);
        let mut best_k = 0usize;
        let mut best_ks = 0u64;
        for c in 0..N_QKIND {
            fill_lobo_stats(&rk_buf, c, &extra_c, &mut c_row);
            let sc = forest_score_int(&self.kind_forests[c], &c_row);
            if sc > best_ks {
                best_ks = sc;
                best_k = c;
            }
        }

        let mut rr_buf = [([0u32; N_QREL], [0u32; N_QREL]); N_QCLS_SCHEMAS];
        self.rel_mem.read_records(&ckeys, None, &mut rr_buf);
        let mut best_r = 0usize;
        let mut best_rs = 0u64;
        for c in 0..N_QREL {
            fill_lobo_stats(&rr_buf, c, &extra_c, &mut c_row);
            let sc = forest_score_int(&self.rel_forests[c], &c_row);
            if sc > best_rs {
                best_rs = sc;
                best_r = c;
            }
        }

        let mut rt_buf = [([0u32; N_QROLE], [0u32; N_QROLE]); N_QTOK_SCHEMAS];
        let mut t_row = [0u8; N_QTOK_FEATS];
        let mut tok_scores: Vec<(usize, i64, i64)> = Vec::with_capacity(toks.len());

        for (i, tok) in toks.iter().enumerate() {
            if tok.shape == 0 {
                continue;
            }
            let tkeys = question_tok_keys(&toks, i);
            self.tok_mem.read_records(&tkeys, None, &mut rt_buf);
            let extra_t = [tok.shape, tok.prep_ctx, tok.pos_q, is_question_function_word(&tok.norm)];
            fill_lobo_stats(&rt_buf, 0, &extra_t, &mut t_row);
            let s_none = forest_score_int(&self.tok_forests[0], &t_row) as i64;
            fill_lobo_stats(&rt_buf, 1, &extra_t, &mut t_row);
            let s_ent = forest_score_int(&self.tok_forests[1], &t_row) as i64;
            fill_lobo_stats(&rt_buf, 2, &extra_t, &mut t_row);
            let s_ref = forest_score_int(&self.tok_forests[2], &t_row) as i64;
            tok_scores.push((i, s_ent - s_none, s_ref - s_none));
        }

        let rel_type = match best_r {
            0 => RelType::Owner,
            1 => RelType::Location,
            2 => RelType::Color,
            _ => RelType::City,
        };
        let mut best_ent_idx: Option<usize> = None;
        let mut best_ent_sc = i64::MIN;
        for &(i, se, _) in &tok_scores {
            if se > best_ent_sc {
                best_ent_sc = se;
                best_ent_idx = Some(i);
            }
        }
        let entity = best_ent_idx.map(|i| toks[i].raw.clone()).unwrap_or_default();

        let kind = match best_k {
            0 => QueryKind::Now,
            1 => QueryKind::First,
            _ => {
                let mut best_pair = (best_ent_idx, None::<usize>, i64::MIN);
                for &(i, se, _) in &tok_scores {
                    for &(j, _, sr) in &tok_scores {
                        if i != j {
                            let sum = se + sr;
                            if sum > best_pair.2 {
                                best_pair = (Some(i), Some(j), sum);
                            }
                        }
                    }
                }
                let ref_val = best_pair.1.map(|j| toks[j].raw.clone()).unwrap_or_default();
                let ent_val = best_pair.0.map(|i| toks[i].raw.clone()).unwrap_or(entity);
                return Query {
                    entity: ent_val,
                    rel_type,
                    kind: QueryKind::Before(ref_val),
                };
            }
        };
        Query { entity, rel_type, kind }
    }
}

// ---------------------------------------------------------------------------
// Complete End-to-End Spanish NL Pipeline (Stage A + Stage B + Stage C)
// ---------------------------------------------------------------------------

pub struct Alana07Pipeline {
    pub role_tagger: RoleTagger07,
    pub question_parser: QuestionParser07,
    pub pred_ops: FastMap<String, WorldOp>,
    pub verb_fallback_ops: FastMap<String, WorldOp>,
    pub low_margin_threshold: u64,
}

#[derive(Clone, Debug)]
pub enum ExtractedStep {
    Known(Event),
    Ambiguous {
        candidates: Vec<Event>,
        tag: String,
    },
    UnseenPredicate {
        pred_sig: String,
        candidate_events: Vec<(WorldOp, Event)>,
    },
}

impl Alana07Pipeline {
    /// Extract an executable step (or ambiguous/unseen-predicate committee branch) from raw Spanish text.
    /// 100% pure integer (`0 FLOPs`), strictly O(L) in sentence length.
    pub fn extract_sentence(
        &self,
        sent: &str,
        turn_id: u32,
        source_id: u32,
        use_committee: bool,
    ) -> ExtractedStep {
        let toks = tokenize_spanish(sent);
        let tags = self.role_tagger.tag_tokens(&toks);
        let roles: Vec<u8> = tags.iter().map(|t| t.best_role).collect();
        let frame = assemble_frame(&toks, &roles, &tags);

        // Modifiers (negation, correction, modality) resolve directly via their cue roles
        if frame.has_neg || frame.has_mod || frame.has_corr {
            let ev = frame_to_event(&frame, WorldOp::SetFact, turn_id, source_id);
            if use_committee && frame.min_margin < self.low_margin_threshold && frame.lowest_tok_idx < roles.len() {
                let mut alt_roles = roles.clone();
                alt_roles[frame.lowest_tok_idx] = tags[frame.lowest_tok_idx].second_role;
                let alt_fr = assemble_frame(&toks, &alt_roles, &tags);
                let alt_op = self.lookup_op(&alt_fr).unwrap_or(WorldOp::Skip);
                let alt_ev = frame_to_event(&alt_fr, alt_op, turn_id, source_id);
                if alt_ev != ev {
                    return ExtractedStep::Ambiguous {
                        candidates: vec![ev, alt_ev],
                        tag: format!("low_margin@t{}", turn_id),
                    };
                }
            }
            return ExtractedStep::Known(ev);
        }

        if frame.core_verb == "<no_pred>" {
            return ExtractedStep::Known(Event::simple(turn_id, source_id, WorldOp::Skip, "", "", frame.rel_hint));
        }

        if let Some(op) = self.lookup_op(&frame) {
            let ev = frame_to_event(&frame, op, turn_id, source_id);
            if use_committee && frame.min_margin < self.low_margin_threshold && frame.lowest_tok_idx < roles.len() {
                let mut alt_roles = roles.clone();
                alt_roles[frame.lowest_tok_idx] = tags[frame.lowest_tok_idx].second_role;
                let alt_fr = assemble_frame(&toks, &alt_roles, &tags);
                let alt_op = self.lookup_op(&alt_fr).unwrap_or(WorldOp::Skip);
                let alt_ev = frame_to_event(&alt_fr, alt_op, turn_id, source_id);
                if alt_ev != ev {
                    return ExtractedStep::Ambiguous {
                        candidates: vec![ev, alt_ev],
                        tag: format!("low_margin@t{}", turn_id),
                    };
                }
            }
            ExtractedStep::Known(ev)
        } else {
            // Unseen predicate!
            if !use_committee {
                return ExtractedStep::Known(Event::simple(turn_id, source_id, WorldOp::Skip, "", "", frame.rel_hint));
            }
            // Select structurally compatible candidate operations, each with exact argument layout!
            let cands = if frame.actor.is_some() && frame.object.is_some() && frame.recipient.is_some() {
                vec![WorldOp::Skip, WorldOp::Transfer]
            } else if frame.object.is_some() && (frame.actor.is_some() || frame.recipient.is_some()) {
                vec![WorldOp::Skip, WorldOp::SetFact, WorldOp::PickUp, WorldOp::DropFreeze]
            } else if frame.actor.is_some() && frame.loc_val.is_some() {
                vec![WorldOp::Skip, WorldOp::MoveFollow, WorldOp::SetFact]
            } else {
                vec![WorldOp::Skip, WorldOp::SetFact]
            };
            let candidate_events: Vec<(WorldOp, Event)> = cands
                .into_iter()
                .map(|op| (op, frame_to_event(&frame, op, turn_id, source_id)))
                .collect();
            ExtractedStep::UnseenPredicate {
                pred_sig: frame.core_verb.clone(),
                candidate_events,
            }
        }
    }

    fn lookup_op(&self, frame: &ParsedFrame) -> Option<WorldOp> {
        if let Some(&op) = self.pred_ops.get(&frame.pred_sig) {
            return Some(op);
        }
        if let Some(&op) = self.verb_fallback_ops.get(&frame.core_verb) {
            return Some(op);
        }
        None
    }
}
