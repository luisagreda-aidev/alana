//! Fair non-state baselines for factorial comparison:
//! 1. `Recency-Entity`: picks the most recent sentence mentioning the queried entity and extracts the nearest candidate value.
//! 2. `Lexical-Search`: BM25/IDF-weighted token-overlap sentence matcher + candidate span extractor.

use crate::extractor::tokenize_spanish;
use crate::hash_sha::{FastMap, FastSet};
use crate::state::norm_key;

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "el" | "la" | "los" | "las" | "un" | "una" | "unos" | "unas" | "de" | "del" | "al" | "a" |
        "en" | "por" | "para" | "con" | "sin" | "sobre" | "entre" | "hacia" | "hasta" | "desde" |
        "y" | "o" | "que" | "quien" | "donde" | "cual" | "como" | "cuando" | "se" | "lo" | "le" |
        "les" | "su" | "sus" | "es" | "son" | "era" | "fue" | "esta" | "estaba" | "estuvo" |
        "ahora" | "actualmente" | "hoy" | "momento" | "este" | "segun" | "primer" |
        "registro" | "principio" | "inicio" | "inicialmente" | "originalmente" | "original" |
        "antes" | "previa" | "inmediatamente" | "llegar" | "ir" | "hallaba" | "encuentra" |
        "manos" | "ubicacion" | "actual" | "lugar" | "registrado" | "ciudad" | "localidad" |
        "color" | "tono" | "presenta" | "tiene" | "tenia" | "poseia" | "vive" | "vivia" |
        "reside" | "actualizacion" | "correccion" | "perdon" | "realidad" | "fe" | "erratas" |
        "aclaracion" | "retroactiva" | "corrijo" | "dato" | "rectificacion" | "ya" | "no" |
        "nunca" | "quiza" | "quizas" | "tal" | "vez" | "posiblemente" | "acaso" | "podria" |
        "ser" | "rumores" | "aunque" | "mientras" | "pese" | "ruido" | "llovia" | "mas" |
        "tarde" | "alli" | "consigo" | "demora" | "sitio" | "instante" | "respuesta" | "dejo" |
        "entro" | "desplazo" | "entrego" | "dio" | "paso" | "recogio" | "tomo" |
        "agarro" | "solto" | "deposito" | "pintaron" | "guarda" | "conserva" | "posee" | "quedo" |
        "control" | "bajo" | "retiene" | "consta" | "tiempo" | "cambio" | "durante" | "nadie" |
        "llamo" | "telefono" | "toda" | "manana" | "parque" | "hablaba" | "miraba" | "viento" |
        "soplo" | "fuerte" | "dia" | "tranquilo" | "sonaron" | "campanas" | "plaza" |
        "corrio" | "brisa" | "fresca" | "pasaron" | "nubes" | "cielo" | "escucho" | "musica" |
        "lejos" | "abrieron" | "ventanas" | "edificio" | "habia" | "gente" | "calle" | "cayo" |
        "lluvia" | "suave" | "amanecer" | "termino" | "reunion" | "temprano"
    )
}

fn content_tokens(sent: &str) -> Vec<(String, String, bool)> {
    let toks = tokenize_spanish(sent);
    let mut out = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        if t.shape == 0 || t.norm.len() <= 1 {
            continue;
        }
        if is_stopword(&t.norm) {
            continue;
        }
        let is_cap = t.shape == 2 || (t.shape == 1 && i > 0);
        out.push((t.raw.clone(), t.norm.clone(), is_cap));
    }
    out
}

/// Extract the best candidate answer token from a matched sentence that is NOT already in the question.
fn extract_candidate_from_sentence(sent: &str, q_norms: &FastSet<String>, prefer_color: bool, prefer_person_or_place: bool) -> Option<String> {
    let toks = tokenize_spanish(sent);
    let mut best_cap: Option<String> = None;
    let mut best_content: Option<String> = None;
    // Scan right-to-left (most salient post-verbal value/location/holder/color in Spanish clauses)
    for t in toks.iter().rev() {
        if t.shape == 0 || t.norm.len() <= 1 || q_norms.contains(&t.norm) || is_stopword(&t.norm) {
            continue;
        }
        if prefer_color && (t.shape == 4 || t.shape == 5 || t.shape == 3) {
            return Some(t.raw.clone());
        }
        if (t.shape == 2 || t.shape == 1) && best_cap.is_none() {
            best_cap = Some(t.raw.clone());
        }
        if best_content.is_none() {
            best_content = Some(t.raw.clone());
        }
    }
    if prefer_person_or_place {
        best_cap.or(best_content)
    } else {
        best_content.or(best_cap)
    }
}

/// Baseline 1: `Recency-Entity` — scans story backwards for the most recent sentence mentioning any
/// non-stopword content term from the question, and returns its rightmost candidate value.
pub fn predict_recency_entity(sentences: &[String], question: &str) -> Option<String> {
    let q_c = content_tokens(question);
    let q_norms: FastSet<String> = q_c.iter().map(|x| x.1.clone()).collect();
    let q_lower = norm_key(question);
    let prefer_color = q_lower.contains("color") || q_lower.contains("tono");
    let prefer_cap = q_lower.contains("quien") || q_lower.contains("ciudad") || q_lower.contains("localidad") || q_lower.contains("vive");

    // Pick entity tokens from question (exclude stopwords)
    for sent in sentences.iter().rev() {
        let s_toks = tokenize_spanish(sent);
        let mentions_entity = s_toks.iter().any(|t| q_norms.contains(&t.norm));
        if mentions_entity {
            if let Some(ans) = extract_candidate_from_sentence(sent, &q_norms, prefer_color, prefer_cap) {
                return Some(ans);
            }
        }
    }
    // Fallback: latest sentence with any candidate
    for sent in sentences.iter().rev() {
        if let Some(ans) = extract_candidate_from_sentence(sent, &q_norms, prefer_color, prefer_cap) {
            return Some(ans);
        }
    }
    None
}

/// Baseline 2: `Lexical-Search` (BM25-style IDF token-overlap sentence matcher).
pub fn predict_lexical_search(sentences: &[String], question: &str) -> Option<String> {
    if sentences.is_empty() {
        return None;
    }
    let q_toks: Vec<String> = tokenize_spanish(question)
        .into_iter()
        .filter(|t| t.shape != 0 && t.norm.len() > 1)
        .map(|t| t.norm)
        .collect();
    let q_content: FastSet<String> = content_tokens(question).into_iter().map(|x| x.1).collect();
    let q_lower = norm_key(question);
    let prefer_color = q_lower.contains("color") || q_lower.contains("tono");
    let prefer_cap = q_lower.contains("quien") || q_lower.contains("ciudad") || q_lower.contains("localidad") || q_lower.contains("vive");

    let n_docs = sentences.len() as f64;
    let mut df: FastMap<String, usize> = FastMap::default();
    let mut doc_toks: Vec<Vec<String>> = Vec::with_capacity(sentences.len());
    let mut total_len = 0usize;

    for s in sentences {
        let ts: Vec<String> = tokenize_spanish(s)
            .into_iter()
            .filter(|t| t.shape != 0 && t.norm.len() > 1)
            .map(|t| t.norm)
            .collect();
        total_len += ts.len();
        let uniq: FastSet<String> = ts.iter().cloned().collect();
        for w in uniq {
            *df.entry(w).or_insert(0) += 1;
        }
        doc_toks.push(ts);
    }
    let avgdl = (total_len as f64 / n_docs).max(1.0);
    let k1 = 1.5;
    let b = 0.75;

    let mut best_score = -1.0f64;
    let mut best_idx = 0usize;
    for (di, ts) in doc_toks.iter().enumerate() {
        let dl = ts.len() as f64;
        let mut tf_map: FastMap<&str, usize> = FastMap::default();
        for w in ts {
            *tf_map.entry(w.as_str()).or_insert(0) += 1;
        }
        let mut score = 0.0f64;
        for qw in &q_toks {
            if let Some(&tf) = tf_map.get(qw.as_str()) {
                let d = *df.get(qw).unwrap_or(&0) as f64;
                let idf = ((n_docs - d + 0.5) / (d + 0.5) + 1.0).ln().max(0.01);
                let weight = if q_content.contains(qw) { 2.5 } else { 0.5 };
                let tf_f = tf as f64;
                score += weight * idf * (tf_f * (k1 + 1.0)) / (tf_f + k1 * (1.0 - b + b * dl / avgdl));
            }
        }
        // Slight tie-breaker towards earlier/later? Keep deterministic first-best (classic BM25 tie-break).
        if score > best_score {
            best_score = score;
            best_idx = di;
        }
    }

    extract_candidate_from_sentence(&sentences[best_idx], &q_content, prefer_color, prefer_cap)
}
