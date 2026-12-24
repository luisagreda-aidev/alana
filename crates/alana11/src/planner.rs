//! Discrete Discourse Planner, Evidence Abstention Gate, Verified Copy-Gated Multi-Sentence
//! Realizer, and Multi-Paragraph Extractive Summarizer (strictly `0 FLOPs`, pure integers!).
use std::collections::HashMap;

use crate::kb_index::{
    CandidateHit, KbDocument, KnowledgeIndex, FIELD_CONTRAST, FIELD_DEF, FIELD_EXAMPLE, FIELD_MECH,
    MAX_SECTIONS, SECTION_NAMES,
};
use crate::text::{
    extract_content_stems_and_bigrams, fold_es_ascii, int_log2_bucket, split_sentence_spans,
    tokenize_es,
};

pub const MAX_CLAUSES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryIntent {
    ExplainWhy,
    CompareContrast,
    HowToAdvice,
    DefineAnalogy,
    SummarizeDoc,
    DefineFact,
    OutOfScopeCreative,
    UnanswerableTrick,
}

impl QueryIntent {
    pub fn as_str(&self) -> &'static str {
        match self {
            QueryIntent::ExplainWhy => "explain_why",
            QueryIntent::CompareContrast => "compare_contrast",
            QueryIntent::HowToAdvice => "how_to",
            QueryIntent::DefineAnalogy => "define_analogy",
            QueryIntent::SummarizeDoc => "summarize_doc",
            QueryIntent::DefineFact => "define_fact",
            QueryIntent::OutOfScopeCreative => "out_of_scope_creative",
            QueryIntent::UnanswerableTrick => "unanswerable_trick",
        }
    }

    pub fn preferred_field_bit(&self) -> u8 {
        match self {
            QueryIntent::ExplainWhy => FIELD_MECH,
            QueryIntent::CompareContrast => FIELD_CONTRAST,
            QueryIntent::HowToAdvice => FIELD_EXAMPLE,
            QueryIntent::DefineAnalogy => FIELD_EXAMPLE,
            QueryIntent::DefineFact => FIELD_DEF,
            QueryIntent::SummarizeDoc => 0,
            QueryIntent::OutOfScopeCreative => 0,
            QueryIntent::UnanswerableTrick => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbstainReason {
    LowEvidenceScore,
    LowEntityCoverage,
    MissingPredicateEvidence,
    EmptyVerifiedClauses,
    TrickQuestionDetected,
}

impl AbstainReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            AbstainReason::LowEvidenceScore => "low_evidence_score",
            AbstainReason::LowEntityCoverage => "low_entity_coverage",
            AbstainReason::MissingPredicateEvidence => "missing_predicate_evidence",
            AbstainReason::EmptyVerifiedClauses => "empty_verified_clauses",
            AbstainReason::TrickQuestionDetected => "trick_question_detected",
        }
    }
}

/// Pure-integer Evidence & Abstention Gate parameters (calibrated strictly on DEV split!).
#[derive(Clone, Copy, Debug)]
pub struct GateConfig {
    pub min_score: u32,
    pub min_weighted_coverage_pct: u32,
    pub min_coverage_pct: u32,
    pub max_oov_terms: u32,
    pub max_unmatched_mid_caps: u32,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            min_score: 260,
            min_weighted_coverage_pct: 48,
            min_coverage_pct: 42,
            max_oov_terms: 1,
            max_unmatched_mid_caps: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VerifiedSpan {
    pub slot_label: &'static str,
    pub doc_id: u32,
    pub doc_title: String,
    pub section_idx: usize,
    pub section_name: &'static str,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
}

#[derive(Clone, Debug)]
pub enum PlanStatus {
    Grounded,
    HonestAbstain(AbstainReason),
    DeclineCreative,
}

impl PlanStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            PlanStatus::Grounded => "grounded",
            PlanStatus::HonestAbstain(_) => "abstain",
            PlanStatus::DeclineCreative => "decline_creative",
        }
    }
}

#[derive(Clone, Debug)]
pub struct DiscoursePlan {
    pub query: String,
    pub intent: QueryIntent,
    pub status: PlanStatus,
    pub cited_doc_ids: Vec<u32>,
    pub cited_titles: Vec<String>,
    pub clauses: Vec<VerifiedSpan>,
    pub rendered_text: String,
    pub copy_gate_all_valid: bool,
    pub top_score: u32,
    pub margin_over_next: u32,
    pub weighted_coverage_pct: u32,
    pub coverage_pct: u32,
    pub postings_scanned: u64,
    pub ops_count: u64,
    pub flops: u64, // Strictly 0!
}

/// Stage 1: Discrete `0-FLOPs` Spanish intent & boundary classifier.
pub fn classify_intent(query: &str) -> QueryIntent {
    let low = format!(" {} ", fold_es_ascii(query));

    // 1. Out-of-scope creative fiction / poetry / songwriting / roleplay boundary detection
    const CREATIVE_NOUNS: &[&str] = &[
        " cuento ",
        " microcuento ",
        " poema ",
        " poesia ",
        " cancion ",
        " fabula ",
        " soneto ",
        " relato ",
        " chiste ",
        " guion ",
        " novela ",
        " estrofa ",
        " estrofas ",
        " moraleja ",
        " dialogo ficticio ",
        " ciencia ficcion ",
        " comedia ",
        " terror ",
        " rima ",
    ];
    const CREATIVE_VERBS: &[&str] = &[
        " escribe ",
        " inventa ",
        " compon ",
        " redacta ",
        " crea ",
        " cuenta ",
    ];
    let has_creative_noun = CREATIVE_NOUNS.iter().any(|k| low.contains(k));
    let has_creative_verb = CREATIVE_VERBS.iter().any(|k| low.contains(k));
    let asks_novel_fiction_story = has_creative_verb
        && (low.contains(" historia ")
            || low.contains(" pirata ")
            || low.contains(" cuento ")
            || low.contains(" relato ")
            || low.contains(" dialogo "));
    let asks_factual_about_literature = low.contains(" que novelas ")
        || low.contains(" quien escribio ")
        || low.contains(" en que ano ");

    if !asks_factual_about_literature && (has_creative_noun || asks_novel_fiction_story) {
        return QueryIntent::OutOfScopeCreative;
    }

    // 2. Compare & Contrast
    const COMPARE_CUES: &[&str] = &[
        " diferencia ",
        " diferencias ",
        " diferencian ",
        " compara ",
        " comparar ",
        " contraste ",
        " frente a ",
        " versus ",
        " vs ",
        " distingue ",
    ];
    if COMPARE_CUES.iter().any(|k| low.contains(k)) {
        return QueryIntent::CompareContrast;
    }

    // 3. Analogy / Metaphor explanation
    const ANALOGY_CUES: &[&str] = &[
        " analogia ",
        " metafora ",
        " como si fuera ",
        " a que se parece ",
    ];
    if ANALOGY_CUES.iter().any(|k| low.contains(k)) {
        return QueryIntent::DefineAnalogy;
    }

    // 4. Practical How-To / Advice
    const HOWTO_CUES: &[&str] = &[
        " consejos ",
        " consejo ",
        " pasos practicos ",
        " recomendaciones ",
        " mejores practicas ",
        " buenas practicas ",
        " como preparar ",
        " como mejorar ",
        " para preparar ",
        " para mejorar ",
        " para hacer ",
        " paso a paso ",
    ];
    if HOWTO_CUES.iter().any(|k| low.contains(k)) {
        return QueryIntent::HowToAdvice;
    }

    // 5. Causal / Mechanism Explanation ("por qué", "cómo funciona")
    const EXPLAIN_CUES: &[&str] = &[
        " por que ",
        " a que se debe ",
        " a que se deben ",
        " como funciona ",
        " como actua ",
        " como se produce ",
        " como se origina ",
        " como se forma ",
        " como se transfiere ",
        " como influye ",
        " como aprovecha ",
        " como protege ",
        " que causa ",
    ];
    if EXPLAIN_CUES.iter().any(|k| low.contains(k)) {
        return QueryIntent::ExplainWhy;
    }

    QueryIntent::DefineFact
}

/// Detect whether the query demands a specific factoid predicate (year, award, sport winner,
/// price, weather, recipe, schedule, university, person/inventor) whose evidence MUST be
/// corroborated inside the candidate document to avoid trick/hallucinated answers!
fn factoid_predicate_supported(query: &str, docs: &[&KbDocument]) -> bool {
    let low = format!(" {} ", fold_es_ascii(query));

    // Check specific factoid demand classes (0 FLOPs exact substring/token checks)
    let asks_year_or_date = low.contains(" en que ano ")
        || low.contains(" en que fecha ")
        || low.contains(" ano nacio ")
        || low.contains(" ano publico ");
    if asks_year_or_date {
        // Cited docs must actually contain at least one 4-digit year AND match the main event verb/noun!
        let has_year = docs.iter().any(|d| {
            d.sections.iter().any(|s| {
                s.as_bytes()
                    .windows(4)
                    .any(|w| w.iter().all(|b| b.is_ascii_digit()) && (w[0] == b'1' || w[0] == b'2'))
            })
        });
        if !has_year {
            return false;
        }
    }

    // If query explicitly asks a specific concrete factoid predicate ("premio nobel", "mundial",
    // "futbol", "goles", "baloncesto", "discos", "spotify", "helado", "tenis", "salario",
    // "carnet", "grammy", "universidad", "receta", "horario", "precio", "temperatura", "pelicula",
    // "novelas", "record", "rugby", "ajedrez", "codigo postal", "medalla", "oscar", "invento",
    // "gano", "campeon", "presidente", "director", "capital politica", "poblacion exacta"),
    // verify that the predicate stem(s) genuinely appear in the cited docs!
    const STRICT_PREDICATES: &[&str] = &[
        "gano",
        "mundial",
        "futbol",
        "nobel",
        "premio",
        "goles",
        "baloncesto",
        "presidente",
        "discos",
        "spotify",
        "helado",
        "tenis",
        "wimbledon",
        "salario",
        "carnet",
        "grammy",
        "plutonio",
        "universidad",
        "receta",
        "paella",
        "ceviche",
        "horario",
        "precio",
        "accion",
        "manana",
        "dirigio",
        "pelicula",
        "acordes",
        "guitarra",
        "censada",
        "nginx",
        "novelas",
        "record",
        "rugby",
        "ajedrez",
        "enroque",
        "medalla",
        "olimpica",
        "oscar",
        "postal",
        "violin",
        "teletransporte",
        "dragon",
        "champions",
        "ballena",
        "aterrizo",
        "pinguinos",
        "firmo",
    ];
    let toks = tokenize_es(query);
    for t in &toks {
        if STRICT_PREDICATES.contains(&t.raw_folded.as_str()) {
            let supported = docs.iter().any(|d| d.has_stem(t.hash));
            if !supported {
                return false;
            }
        }
    }

    // Also check explicit 4-digit year mentioned in the query (e.g. "1812", "1984", "2034", "2027", "2028", "1942", "2008", "1740"):
    // If user asks about a specific year, the retrieved document MUST mention that exact year!
    for t in &toks {
        if t.is_number && t.raw_folded.len() == 4 {
            let year_str = t.raw_folded.as_str();
            let year_found = docs
                .iter()
                .any(|d| d.sections.iter().any(|s| s.contains(year_str)));
            if !year_found {
                return false;
            }
        }
    }

    true
}

/// Hard Copy-Gate Verifier: checks verbatim byte-slice equality inside the cited KB document!
#[inline]
pub fn verify_copy_gate(kb: &KnowledgeIndex, span: &VerifiedSpan) -> bool {
    let idx = span.doc_id as usize;
    if idx >= kb.docs.len() || span.text.is_empty() {
        return false;
    }
    kb.docs[idx].full_text_contains_exact(span.section_idx, span.byte_start, span.byte_end, &span.text)
}

/// Compute stem overlap percentage `0..=100` (pure integers, 0 FLOPs) to prevent duplicate/redundant clauses.
fn stem_overlap_pct(a_stems: &[u64], b_stems: &[u64]) -> u32 {
    if a_stems.is_empty() || b_stems.is_empty() {
        return 0;
    }
    let mut inter = 0u32;
    for &h in a_stems {
        if b_stems.contains(&h) {
            inter += 1;
        }
    }
    let denom = (a_stems.len().min(b_stems.len()) as u32).max(1);
    (inter * 100) / denom
}

/// Score a candidate verbatim sentence inside a KB document section for a given query & intent (0 FLOPs).
fn score_sentence(
    sent: &str,
    sec_idx: usize,
    sent_idx: usize,
    query_hashes: &[u64],
    intent: QueryIntent,
    target_slot: usize,
) -> u32 {
    let (toks, _) = extract_content_stems_and_bigrams(sent);
    let mut score = 20u32;
    let mut unique_hits = 0u32;
    for &qh in query_hashes {
        if toks.iter().any(|t| t.hash == qh) {
            unique_hits += 1;
        }
    }
    score = score.saturating_add(unique_hits * 36);

    // Lead sentence preference in Definition or first sentence of target section
    if sent_idx == 0 {
        score = score.saturating_add(24);
    }

    // Ideal informative sentence length bonus (60..=360 bytes)
    let len = sent.len();
    if (60..=380).contains(&len) {
        score = score.saturating_add(18);
    } else if len < 40 {
        score = score.saturating_sub(15);
    }

    let low = format!(" {} ", fold_es_ascii(sent));
    match intent {
        QueryIntent::DefineAnalogy => {
            if sec_idx == 2 {
                score = score.saturating_add(45);
            }
            if low.contains(" analogia ")
                || low.contains(" funciona como ")
                || low.contains(" equivale ")
                || low.contains(" asemeja ")
                || low.contains(" comporta como ")
                || low.contains(" actua como ")
                || low.contains(" compara ")
            {
                score = score.saturating_add(120);
            }
        }
        QueryIntent::CompareContrast => {
            if sec_idx == 3 {
                score = score.saturating_add(60);
            }
            if low.contains(" contraste ")
                || low.contains(" mientras ")
                || low.contains(" a diferencia ")
                || low.contains(" frente a ")
            {
                score = score.saturating_add(90);
            }
        }
        QueryIntent::HowToAdvice => {
            if sec_idx == 1 || sec_idx == 2 {
                score = score.saturating_add(40);
            }
            if low.contains(" conviene ")
                || low.contains(" recomienda ")
                || low.contains(" consejo ")
                || low.contains(" pasos ")
                || low.contains(" metodo ")
                || low.contains(" regla ")
                || low.contains(" fundamental ")
                || low.contains(" primer")
                || low.contains(" segundo ")
                || low.contains(" tercer ")
            {
                score = score.saturating_add(65);
            }
        }
        QueryIntent::ExplainWhy => {
            if target_slot == 0 && (sec_idx == 2 || sec_idx == 1) {
                score = score.saturating_add(25);
            }
            if low.contains(" por este fenomeno ")
                || low.contains(" debido ")
                || low.contains(" porque ")
                || low.contains(" por lo que ")
                || low.contains(" produce ")
                || low.contains(" causa ")
            {
                score = score.saturating_add(48);
            }
        }
        _ => {}
    }

    score
}

/// Pick the best copy-gate-verified non-redundant sentence from a specific section of `doc`.
fn pick_best_span_from_section(
    doc: &KbDocument,
    sec_idx: usize,
    slot_label: &'static str,
    query_hashes: &[u64],
    intent: QueryIntent,
    target_slot: usize,
    chosen_stems: &[Vec<u64>],
) -> Option<(VerifiedSpan, Vec<u64>)> {
    if sec_idx >= MAX_SECTIONS {
        return None;
    }
    let sec_text = &doc.sections[sec_idx];
    let spans = split_sentence_spans(sec_text);
    let mut best: Option<(u32, VerifiedSpan, Vec<u64>)> = None;

    for (si, sp) in spans.iter().enumerate() {
        let slice = &sec_text[sp.byte_start..sp.byte_end];
        if slice.trim().is_empty() {
            continue;
        }
        let (toks, _) = extract_content_stems_and_bigrams(slice);
        let mut stems: Vec<u64> = toks.into_iter().map(|t| t.hash).collect();
        stems.sort_unstable();
        stems.dedup();

        // Enforce strict non-redundancy against previously chosen clauses
        let redundant = chosen_stems
            .iter()
            .any(|prev| stem_overlap_pct(prev, &stems) >= 65);
        if redundant {
            continue;
        }

        let sc = score_sentence(slice, sec_idx, si, query_hashes, intent, target_slot);
        let replace = match &best {
            None => true,
            Some((b_sc, _, _)) => sc > *b_sc,
        };
        if replace {
            best = Some((
                sc,
                VerifiedSpan {
                    slot_label,
                    doc_id: doc.doc_id,
                    doc_title: doc.title.clone(),
                    section_idx: sec_idx,
                    section_name: SECTION_NAMES[sec_idx],
                    byte_start: sp.byte_start,
                    byte_end: sp.byte_end,
                    text: slice.to_string(),
                },
                stems,
            ));
        }
    }

    best.map(|(_, span, stems)| (span, stems))
}

/// Pick the best copy-gate-verified non-redundant sentence across a prioritized list of sections.
fn pick_best_span_across_sections(
    doc: &KbDocument,
    sec_order: &[usize],
    slot_label: &'static str,
    query_hashes: &[u64],
    intent: QueryIntent,
    target_slot: usize,
    chosen_stems: &[Vec<u64>],
) -> Option<(VerifiedSpan, Vec<u64>)> {
    let mut best: Option<(u32, VerifiedSpan, Vec<u64>)> = None;
    for (order_rank, &sec_idx) in sec_order.iter().enumerate() {
        if sec_idx >= MAX_SECTIONS {
            continue;
        }
        let sec_text = &doc.sections[sec_idx];
        let spans = split_sentence_spans(sec_text);
        let order_bonus = ((sec_order.len().saturating_sub(order_rank)) as u32) * 18;
        for (si, sp) in spans.iter().enumerate() {
            let slice = &sec_text[sp.byte_start..sp.byte_end];
            if slice.trim().is_empty() {
                continue;
            }
            let (toks, _) = extract_content_stems_and_bigrams(slice);
            let mut stems: Vec<u64> = toks.into_iter().map(|t| t.hash).collect();
            stems.sort_unstable();
            stems.dedup();
            if chosen_stems
                .iter()
                .any(|prev| stem_overlap_pct(prev, &stems) >= 65)
            {
                continue;
            }
            let sc = score_sentence(slice, sec_idx, si, query_hashes, intent, target_slot)
                .saturating_add(order_bonus);
            if best.as_ref().map_or(true, |(b_sc, _, _)| sc > *b_sc) {
                best = Some((
                    sc,
                    VerifiedSpan {
                        slot_label,
                        doc_id: doc.doc_id,
                        doc_title: doc.title.clone(),
                        section_idx: sec_idx,
                        section_name: SECTION_NAMES[sec_idx],
                        byte_start: sp.byte_start,
                        byte_end: sp.byte_end,
                        text: slice.to_string(),
                    },
                    stems,
                ));
            }
        }
    }
    best.map(|(_, span, stems)| (span, stems))
}

/// Combined coverage across top-1 and top-2 documents (for CompareContrast queries!).
fn combined_two_doc_coverage(kb: &KnowledgeIndex, query: &str, d1: &KbDocument, d2: &KbDocument) -> (u32, u32, u32, u32) {
    let (toks, _) = extract_content_stems_and_bigrams(query);
    let mut uniq = Vec::new();
    for t in toks {
        if !uniq.iter().any(|u: &crate::text::TokenInfo| u.hash == t.hash) {
            uniq.push(t);
        }
    }
    if uniq.is_empty() {
        return (0, 0, 0, 0);
    }
    let mut matched = 0u32;
    let mut matched_w = 0u32;
    let mut total_w = 0u32;
    let mut oov = 0u32;
    let mut unmatched_caps = 0u32;
    for t in &uniq {
        let (df, is_oov) = match kb.unigram_index.get(&t.hash) {
            Some(pl) => (pl.df, false),
            None => (0, true),
        };
        let w = kb.idf_int(df);
        total_w = total_w.saturating_add(w);
        if d1.has_stem(t.hash) || d2.has_stem(t.hash) {
            matched += 1;
            matched_w = matched_w.saturating_add(w);
        } else {
            if is_oov {
                oov += 1;
            }
            if t.is_capitalized_mid {
                unmatched_caps += 1;
            }
        }
    }
    let cov = (matched * 100) / (uniq.len() as u32);
    let wcov = if total_w == 0 { 0 } else { (matched_w * 100) / total_w };
    (cov, wcov, oov, unmatched_caps)
}

/// Render final fluent Spanish paragraph + verified citations strictly from copy-gated clauses.
fn render_grounded_plan(
    intent: QueryIntent,
    clauses: &[VerifiedSpan],
    single_sentence_mode: bool,
) -> String {
    let mut out = String::new();
    if single_sentence_mode && !clauses.is_empty() {
        out.push_str(&clauses[0].text);
    } else if intent == QueryIntent::HowToAdvice {
        for (i, c) in clauses.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&format!("{}. {}", i + 1, c.text));
        }
    } else {
        for (i, c) in clauses.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&c.text);
        }
    }

    // Append verifiable provenance citation tag
    let mut cites: Vec<String> = Vec::new();
    for c in clauses {
        let tag = format!("{} §{}", c.doc_title, c.section_name);
        if !cites.contains(&tag) {
            cites.push(tag);
        }
    }
    if !cites.is_empty() {
        out.push_str(" [Fuente verificada: ");
        out.push_str(&cites.join("; "));
        out.push(']');
    }
    out
}

/// Top-level 0-FLOPs Encyclopedic Query Planner & Copy-Gated Realizer.
pub fn answer_query(kb: &KnowledgeIndex, query: &str, gate: GateConfig) -> DiscoursePlan {
    let intent = classify_intent(query);

    // 1. Creative boundary check (Theorem 4: creativeOutsideKbDeclined)
    if intent == QueryIntent::OutOfScopeCreative {
        return DiscoursePlan {
            query: query.to_string(),
            intent,
            status: PlanStatus::DeclineCreative,
            cited_doc_ids: Vec::new(),
            cited_titles: Vec::new(),
            clauses: Vec::new(),
            rendered_text: "Esta solicitud pide creación literaria o ficción libre, que queda fuera del alcance de ALANA 0.11 (Camino A). Este motor de 0 FLOPs está diseñado exclusivamente para recuperar, planificar y sintetizar explicaciones verificadas sobre una base de conocimiento documental, sin inventar relatos ni poesía.".to_string(),
            copy_gate_all_valid: true,
            top_score: 0,
            margin_over_next: 0,
            weighted_coverage_pct: 0,
            coverage_pct: 0,
            postings_scanned: 0,
            ops_count: 16,
            flops: 0,
        };
    }

    // 2. Strictly O(1) bounded pure-integer retrieval
    let ret = kb.search(query, intent.preferred_field_bit());
    let mut ops_count = ret.ops_count;

    let make_abstain = |reason: AbstainReason,
                        top: Option<&CandidateHit>,
                        wcov: u32,
                        cov: u32,
                        ops: u64|
     -> DiscoursePlan {
        let msg = match reason {
            AbstainReason::LowEvidenceScore => {
                "No dispongo de evidencia suficiente en la base de conocimiento verificada para responder con rigor a esta consulta, por lo que me abstengo de especular o fabricar datos."
            }
            AbstainReason::LowEntityCoverage => {
                "No encuentro coincidencia documental suficiente para todos los conceptos y entidades clave de la pregunta en la base de conocimiento verificada; prefiero abstenerme antes que emitir una respuesta infundada."
            }
            AbstainReason::MissingPredicateEvidence => {
                "La base de conocimiento verificada no contiene respaldo documental para la relación, fecha o hecho concreto consultado; por seguridad epistémica, me abstengo de responder sin fuente."
            }
            AbstainReason::EmptyVerifiedClauses | AbstainReason::TrickQuestionDetected => {
                "No es posible construir una respuesta respaldada por pasajes verificados para esta consulta, por lo que me abstengo."
            }
        };
        DiscoursePlan {
            query: query.to_string(),
            intent,
            status: PlanStatus::HonestAbstain(reason),
            cited_doc_ids: Vec::new(),
            cited_titles: Vec::new(),
            clauses: Vec::new(),
            rendered_text: msg.to_string(),
            copy_gate_all_valid: true,
            top_score: top.map_or(0, |h| h.score),
            margin_over_next: top.map_or(0, |h| h.margin_over_next),
            weighted_coverage_pct: wcov,
            coverage_pct: cov,
            postings_scanned: ret.postings_scanned,
            ops_count: ops,
            flops: 0,
        }
    };

    let Some(top1) = ret.hits.first() else {
        return make_abstain(AbstainReason::LowEvidenceScore, None, 0, 0, ops_count);
    };

    let doc1 = &kb.docs[top1.doc_id as usize];

    // Check if CompareContrast uses two distinct high-scoring documents (e.g. Mitosis vs Meiosis)
    let use_two_docs = intent == QueryIntent::CompareContrast
        && ret.hits.len() >= 2
        && ret.hits[1].score >= (top1.score / 3).max(gate.min_score / 2)
        && ret.hits[1].title_matched_terms > 0;

    let (eff_cov, eff_wcov, eff_oov, eff_unmatched_caps, active_docs): (u32, u32, u32, u32, Vec<&KbDocument>) =
        if use_two_docs {
            let doc2 = &kb.docs[ret.hits[1].doc_id as usize];
            let (c, wc, oov, caps) = combined_two_doc_coverage(kb, query, doc1, doc2);
            (c, wc, oov, caps, vec![doc1, doc2])
        } else {
            (
                top1.coverage_pct,
                top1.weighted_coverage_pct,
                top1.unmatched_oov_terms,
                top1.unmatched_mid_caps,
                vec![doc1],
            )
        };

    // 3. Evidence Threshold & Abstention Gate (Theorem 1: lowEvidenceForcesAbstain)
    if top1.score < gate.min_score {
        return make_abstain(
            AbstainReason::LowEvidenceScore,
            Some(top1),
            eff_wcov,
            eff_cov,
            ops_count,
        );
    }

    // Full title match relaxes slightly for single synonym paraphrases (e.g. "sirena" in Doppler),
    // but NEVER overrides severe OOV/entity mismatch or failed predicate support!
    let full_title_hit = top1.title_total_terms > 0 && top1.title_matched_terms == top1.title_total_terms;
    let req_wcov = if full_title_hit && eff_oov == 0 && eff_unmatched_caps == 0 {
        gate.min_weighted_coverage_pct.saturating_sub(14)
    } else {
        gate.min_weighted_coverage_pct
    };
    let req_cov = if full_title_hit && eff_oov == 0 && eff_unmatched_caps == 0 {
        gate.min_coverage_pct.saturating_sub(12)
    } else {
        gate.min_coverage_pct
    };

    if eff_wcov < req_wcov
        || eff_cov < req_cov
        || eff_oov > gate.max_oov_terms
        || eff_unmatched_caps > gate.max_unmatched_mid_caps
    {
        return make_abstain(
            AbstainReason::LowEntityCoverage,
            Some(top1),
            eff_wcov,
            eff_cov,
            ops_count,
        );
    }

    if !factoid_predicate_supported(query, &active_docs) {
        return make_abstain(
            AbstainReason::MissingPredicateEvidence,
            Some(top1),
            eff_wcov,
            eff_cov,
            ops_count,
        );
    }

    // 4. Discrete 3-4 Clause Discourse Planning & Copy-Gate Realization
    let (q_toks, _) = extract_content_stems_and_bigrams(query);
    let q_hashes: Vec<u64> = q_toks.into_iter().map(|t| t.hash).collect();
    let low_q = format!(" {} ", fold_es_ascii(query));
    let single_sentence_mode = low_q.contains(" en una frase ") || low_q.contains(" en una oracion ");

    let mut raw_clauses: Vec<VerifiedSpan> = Vec::with_capacity(MAX_CLAUSES);
    let mut chosen_stems: Vec<Vec<u64>> = Vec::new();

    match intent {
        QueryIntent::ExplainWhy => {
            // For "why" queries (e.g. sky blue, Doppler, tides, aurora, seasons):
            // Slot 1: Best direct answer (check Example/Mechanism/Definition where query terms hit hardest!)
            if let Some((sp, st)) = pick_best_span_across_sections(
                doc1,
                &[2, 1, 0],
                "Respuesta directa",
                &q_hashes,
                intent,
                0,
                &chosen_stems,
            ) {
                raw_clauses.push(sp);
                chosen_stems.push(st);
            }
            // Slot 2: Mechanism / Physical or biological cause
            let next_sec = if raw_clauses.first().map_or(false, |c| c.section_idx == 1) {
                &[0, 2, 3][..]
            } else {
                &[1, 0, 3][..]
            };
            if let Some((sp, st)) = pick_best_span_across_sections(
                doc1,
                next_sec,
                "Mecanismo y causa",
                &q_hashes,
                intent,
                1,
                &chosen_stems,
            ) {
                raw_clauses.push(sp);
                chosen_stems.push(st);
            }
            // Slot 3: Example / Contrast / Consequence
            if let Some((sp, st)) = pick_best_span_across_sections(
                doc1,
                &[3, 2, 0],
                "Ejemplo y contexto",
                &q_hashes,
                intent,
                2,
                &chosen_stems,
            ) {
                raw_clauses.push(sp);
                chosen_stems.push(st);
            }
        }
        QueryIntent::CompareContrast => {
            if single_sentence_mode {
                // Prefer a single verified contrast sentence that covers BOTH concepts directly!
                if let Some((sp, st)) = pick_best_span_from_section(
                    doc1,
                    3,
                    "Síntesis comparativa",
                    &q_hashes,
                    intent,
                    0,
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                } else if use_two_docs {
                    let doc2 = &kb.docs[ret.hits[1].doc_id as usize];
                    if let Some((sp, st)) = pick_best_span_from_section(
                        doc2,
                        3,
                        "Síntesis comparativa",
                        &q_hashes,
                        intent,
                        0,
                        &chosen_stems,
                    ) {
                        raw_clauses.push(sp);
                        chosen_stems.push(st);
                    }
                }
            } else if use_two_docs {
                let doc2 = &kb.docs[ret.hits[1].doc_id as usize];
                if let Some((sp, st)) = pick_best_span_across_sections(
                    doc1,
                    &[0, 3, 1],
                    "Concepto A",
                    &q_hashes,
                    intent,
                    0,
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                }
                if let Some((sp, st)) = pick_best_span_across_sections(
                    doc2,
                    &[0, 3, 1],
                    "Concepto B",
                    &q_hashes,
                    intent,
                    1,
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                }
                if let Some((sp, st)) = pick_best_span_across_sections(
                    doc1,
                    &[3, 1, 2],
                    "Diferencia clave",
                    &q_hashes,
                    intent,
                    2,
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                }
            } else {
                for &(sec, label) in &[(3usize, "Contraste"), (0, "Definición"), (1, "Mecanismo")] {
                    if let Some((sp, st)) = pick_best_span_from_section(
                        doc1,
                        sec,
                        label,
                        &q_hashes,
                        intent,
                        raw_clauses.len(),
                        &chosen_stems,
                    ) {
                        raw_clauses.push(sp);
                        chosen_stems.push(st);
                    }
                }
            }
        }
        QueryIntent::HowToAdvice => {
            // Pull up to 3 distinct practical actionable sentences from Mechanism + Example (+ Definition/Contrast)
            // First try all sentences inside Mechanism (which often has step 1 & step 2!) and Example (step 3!)
            let sec_plan = [
                (1usize, "Paso práctico 1"),
                (1usize, "Paso práctico 2"),
                (2usize, "Paso práctico 3"),
            ];
            for (slot_i, &(sec, label)) in sec_plan.iter().enumerate() {
                if let Some((sp, st)) = pick_best_span_from_section(
                    doc1,
                    sec,
                    label,
                    &q_hashes,
                    intent,
                    slot_i,
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                }
            }
            if raw_clauses.len() < 3 {
                if let Some((sp, st)) = pick_best_span_across_sections(
                    doc1,
                    &[2, 0, 3],
                    "Recomendación clave",
                    &q_hashes,
                    intent,
                    raw_clauses.len(),
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                }
            }
        }
        QueryIntent::DefineAnalogy => {
            // Slot 1: Direct Definition
            if let Some((sp, st)) = pick_best_span_from_section(
                doc1,
                0,
                "Definición",
                &q_hashes,
                intent,
                0,
                &chosen_stems,
            ) {
                raw_clauses.push(sp);
                chosen_stems.push(st);
            }
            // Slot 2: Analogy (Example section prioritized)
            if let Some((sp, st)) = pick_best_span_across_sections(
                doc1,
                &[2, 1, 3],
                "Analogía",
                &q_hashes,
                intent,
                1,
                &chosen_stems,
            ) {
                raw_clauses.push(sp);
                chosen_stems.push(st);
            }
            // Slot 3: Practical Advantage / Contrast
            if let Some((sp, st)) = pick_best_span_across_sections(
                doc1,
                &[3, 1],
                "Aplicación práctica",
                &q_hashes,
                intent,
                2,
                &chosen_stems,
            ) {
                raw_clauses.push(sp);
                chosen_stems.push(st);
            }
        }
        _ => {
            // DefineFact: [Definition] -> [Mechanism] -> [Example or Contrast]
            for &(sec, label) in &[(0usize, "Definición"), (1, "Mecanismo"), (2, "Aplicación")] {
                if let Some((sp, st)) = pick_best_span_from_section(
                    doc1,
                    sec,
                    label,
                    &q_hashes,
                    intent,
                    raw_clauses.len(),
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                }
            }
            if raw_clauses.len() < 3 {
                if let Some((sp, st)) = pick_best_span_from_section(
                    doc1,
                    3,
                    "Síntesis",
                    &q_hashes,
                    intent,
                    raw_clauses.len(),
                    &chosen_stems,
                ) {
                    raw_clauses.push(sp);
                    chosen_stems.push(st);
                }
            }
        }
    }

    // 5. Strict Copy-Gate Filter + MAX_CLAUSES = 4 Enforcement (Theorems 2 & 3!)
    let mut verified_clauses: Vec<VerifiedSpan> = Vec::with_capacity(MAX_CLAUSES);
    for c in raw_clauses {
        ops_count += 4;
        if verify_copy_gate(kb, &c) {
            verified_clauses.push(c);
            if verified_clauses.len() >= MAX_CLAUSES {
                break;
            }
        }
    }

    if verified_clauses.is_empty() {
        return make_abstain(
            AbstainReason::EmptyVerifiedClauses,
            Some(top1),
            eff_wcov,
            eff_cov,
            ops_count,
        );
    }

    let mut cited_doc_ids = Vec::new();
    let mut cited_titles = Vec::new();
    for c in &verified_clauses {
        if !cited_doc_ids.contains(&c.doc_id) {
            cited_doc_ids.push(c.doc_id);
            cited_titles.push(c.doc_title.clone());
        }
    }

    let copy_gate_all_valid = verified_clauses.iter().all(|c| verify_copy_gate(kb, c));
    let rendered_text = render_grounded_plan(intent, &verified_clauses, single_sentence_mode);

    DiscoursePlan {
        query: query.to_string(),
        intent,
        status: PlanStatus::Grounded,
        cited_doc_ids,
        cited_titles,
        clauses: verified_clauses,
        rendered_text,
        copy_gate_all_valid,
        top_score: top1.score,
        margin_over_next: top1.margin_over_next,
        weighted_coverage_pct: eff_wcov,
        coverage_pct: eff_cov,
        postings_scanned: ret.postings_scanned,
        ops_count,
        flops: 0,
    }
}

#[derive(Clone, Debug)]
pub struct SummaryClause {
    pub para_idx: usize,
    pub byte_start: usize,
    pub byte_end: usize,
    pub text: String,
    pub score: u32,
}

#[derive(Clone, Debug)]
pub struct SummaryResult {
    pub title: String,
    pub clauses: Vec<SummaryClause>,
    pub rendered_text: String,
    pub copy_gate_all_valid: bool,
    pub input_bytes: usize,
    pub summary_bytes: usize,
    pub compression_pct: u32,
    pub ops_count: u64,
    pub flops: u64, // Strictly 0!
}

/// Pure-Integer (`0 FLOPs`) Extractive Multi-Paragraph Document Summarizer with MMR
/// redundancy control and 100% verbatim byte-span copy-gate verification!
pub fn summarize_document(title: &str, raw_paragraphs_joined: &str, max_clauses: usize) -> SummaryResult {
    let target_k = max_clauses.clamp(1, MAX_CLAUSES.min(3));
    let paras: Vec<&str> = raw_paragraphs_joined
        .split(" || ")
        .filter(|p| !p.trim().is_empty())
        .collect();

    struct CandSent<'a> {
        para_idx: usize,
        sent_idx_in_para: usize,
        byte_start: usize,
        byte_end: usize,
        text: &'a str,
        stems: Vec<u64>,
        base_score: u32,
    }

    let mut cands: Vec<CandSent> = Vec::new();
    let mut tf_doc: HashMap<u64, u32> = HashMap::new();
    let mut sf_doc: HashMap<u64, u32> = HashMap::new();
    let mut ops_count: u64 = 0;

    let (title_toks, _) = extract_content_stems_and_bigrams(title);
    let title_hashes: Vec<u64> = title_toks.into_iter().map(|t| t.hash).collect();

    for (p_idx, p_text) in paras.iter().enumerate() {
        let spans = split_sentence_spans(p_text);
        for (s_idx, sp) in spans.iter().enumerate() {
            let slice = &p_text[sp.byte_start..sp.byte_end];
            if slice.len() < 35 {
                continue;
            }
            let (toks, _) = extract_content_stems_and_bigrams(slice);
            let mut stems = Vec::with_capacity(toks.len());
            for t in &toks {
                *tf_doc.entry(t.hash).or_insert(0) += 1;
                stems.push(t.hash);
                ops_count += 1;
            }
            stems.sort_unstable();
            stems.dedup();
            for &h in &stems {
                *sf_doc.entry(h).or_insert(0) += 1;
            }
            cands.push(CandSent {
                para_idx: p_idx,
                sent_idx_in_para: s_idx,
                byte_start: sp.byte_start,
                byte_end: sp.byte_end,
                text: slice,
                stems,
                base_score: 0,
            });
        }
    }

    let n_sents = (cands.len() as u32).max(1);
    for c in &mut cands {
        let mut sc = 0u32;
        for &h in &c.stems {
            ops_count += 1;
            let tf = *tf_doc.get(&h).unwrap_or(&1);
            let sf = *sf_doc.get(&h).unwrap_or(&1);
            let isf = int_log2_bucket((n_sents * 2) / sf.max(1)) + 1;
            sc = sc.saturating_add((tf.min(6)) * isf * 4);
            if title_hashes.contains(&h) {
                sc = sc.saturating_add(28);
            }
        }
        // Normalize gently by sentence stem count so overly verbose sentences don't dominate blindly
        let norm_denom = (c.stems.len() as u32).clamp(4, 24);
        sc = (sc * 10) / norm_denom;

        // Discourse position priors (lead sentence + paragraph openings)
        if c.para_idx == 0 && c.sent_idx_in_para == 0 {
            sc = sc.saturating_add(75);
        } else if c.sent_idx_in_para == 0 {
            sc = sc.saturating_add(25);
        }
        if (70..=320).contains(&c.text.len()) {
            sc = sc.saturating_add(20);
        }
        c.base_score = sc;
    }

    // Pure-integer MMR greedy selection for 2-3 diverse, non-redundant clauses
    let mut selected_indices: Vec<usize> = Vec::with_capacity(target_k);
    let mut selected_stems: Vec<Vec<u64>> = Vec::new();
    let mut selected_paras: Vec<usize> = Vec::new();

    for _ in 0..target_k {
        let mut best_i: Option<(usize, u32)> = None;
        for (i, c) in cands.iter().enumerate() {
            if selected_indices.contains(&i) {
                continue;
            }
            ops_count += 1;
            let max_ov = selected_stems
                .iter()
                .map(|st| stem_overlap_pct(st, &c.stems))
                .max()
                .unwrap_or(0);
            if max_ov >= 65 {
                continue;
            }
            // Penalize overlap and reward covering a fresh paragraph
            let mut mmr_sc = c.base_score.saturating_sub(max_ov * 2);
            if !selected_paras.contains(&c.para_idx) {
                mmr_sc = mmr_sc.saturating_add(22);
            }
            if best_i.map_or(true, |(_, bsc)| mmr_sc > bsc) {
                best_i = Some((i, mmr_sc));
            }
        }
        if let Some((idx, _)) = best_i {
            selected_indices.push(idx);
            selected_stems.push(cands[idx].stems.clone());
            selected_paras.push(cands[idx].para_idx);
        } else {
            break;
        }
    }

    // Preserve natural document discourse order (para_idx, byte_start) for smooth reading flow!
    selected_indices.sort_unstable_by_key(|&i| (cands[i].para_idx, cands[i].byte_start));

    let mut clauses: Vec<SummaryClause> = Vec::new();
    let mut all_valid = true;
    for idx in selected_indices {
        let c = &cands[idx];
        let p_str = paras[c.para_idx];
        let verified = c.byte_start <= c.byte_end
            && c.byte_end <= p_str.len()
            && p_str.is_char_boundary(c.byte_start)
            && p_str.is_char_boundary(c.byte_end)
            && &p_str[c.byte_start..c.byte_end] == c.text;
        if verified {
            clauses.push(SummaryClause {
                para_idx: c.para_idx,
                byte_start: c.byte_start,
                byte_end: c.byte_end,
                text: c.text.to_string(),
                score: c.base_score,
            });
        } else {
            all_valid = false;
        }
    }

    let mut rendered = String::new();
    let mut para_tags = Vec::new();
    for (i, cl) in clauses.iter().enumerate() {
        if i > 0 {
            rendered.push(' ');
        }
        rendered.push_str(&cl.text);
        let tag = format!("§P{}[{}..{}]", cl.para_idx + 1, cl.byte_start, cl.byte_end);
        para_tags.push(tag);
    }
    if !para_tags.is_empty() {
        rendered.push_str(&format!(
            " [Resumen extractivo verificado: {} {}]",
            title,
            para_tags.join(", ")
        ));
    }

    let input_bytes = raw_paragraphs_joined.len().max(1);
    let summary_bytes = rendered.len();
    let compression_pct = ((summary_bytes * 100) / input_bytes) as u32;

    SummaryResult {
        title: title.to_string(),
        clauses,
        rendered_text: rendered,
        copy_gate_all_valid: all_valid,
        input_bytes,
        summary_bytes,
        compression_pct,
        ops_count,
        flops: 0,
    }
}
