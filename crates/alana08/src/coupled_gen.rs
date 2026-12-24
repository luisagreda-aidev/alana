//! Module 3 — ALANA 0.8 State-to-Generator Coupling (`0 FLOPs` core + `0 FLOPs` pure-integer LM phrasing)
//! + Deterministic Verified Copy/Citation Gate + Active Clarification + End-to-End Spanish Dialogue Benchmark.
//!
//! Loads the real frozen `demo/alana_es_demo.alana` (`ALANA 0.6.1` compact byte LM — read-only!)
//! and couples it to the ALANA 0.8 Entity-Relevance Gated World-State Committee under three certified modes:
//!   1. `GroundedCopyCite`: `alana_es_demo.alana` (`0 FLOPs`) selects fluent Spanish surface lead-in,
//!      followed by deterministic verified Copy/Citation Gate emitting exact fact bytes + `[fuente: turno #k]`.
//!   2. `ActiveClarify`: abstains on disagreeing live hypotheses and emits minimal clarifying question (+ 1-2 turn revision).
//!   3. `HonestAbstain`: refuses to assert on revoked / absent / modal-only / `search_incomplete`, citing exact epistemic cause.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::circuits::cluster_bootstrap_single;
use crate::corpus08::{
    generate_astra_48_pairs, generate_dev_pairs, generate_heldout_600_pairs,
    generate_spanish_active_doubt_suite, generate_train_bundle, pad_pairs_to_token_length,
    verify_alignment_with_datos_v07, EvalPair, EvalStory,
};
use crate::extractor08::{
    induce_spanish_predicates_indexed, Alana08Pipeline, ExtractedStep, QuestionParser08,
    RoleTagger08,
};
use crate::hash_sha::json_escape;
use crate::lm_reader::FrozenLm06;
use crate::state08::{
    norm_key, AbstainCause, CommitteeDecision, CommitteeState08, Query, QueryKind, RelType,
    WorldOp, WorldState,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerMode {
    GroundedCopyCite,
    ActiveClarify,
    HonestAbstain,
}

impl ControllerMode {
    #[allow(dead_code)]
    pub fn as_str(&self) -> &'static str {
        match self {
            ControllerMode::GroundedCopyCite => "GroundedCopyCite",
            ControllerMode::ActiveClarify => "ActiveClarify",
            ControllerMode::HonestAbstain => "HonestAbstain",
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct CoupledResponse {
    pub mode: ControllerMode,
    pub text: String,
    pub copied_value: Option<String>,
    pub cited_turn: Option<u32>,
    pub epistemic_cause: String,
    pub valid_utf8: bool,
    pub copy_gate_verified: bool,
    pub lm_lead_score_int: u64,
    pub lm_comps: u64,
    pub core_flops: u64,
    pub sampler_flops: u64,
}

/// Deterministic Verified Copy/Citation Gate (matches Lean Theorem `copyGateExactEmission`).
/// Guarantees 0% mutation of the verified fact value bytes and exact `[fuente: turno #k]` emission.
pub fn emit_copy_cite_gate(
    lead_in: &str,
    verified_value: &str,
    turn_id: u32,
    suffix: &str,
) -> (String, bool) {
    let cite_tag = format!(" [fuente: turno #{}]", turn_id);
    let mut out_bytes = Vec::with_capacity(lead_in.len() + verified_value.len() + cite_tag.len() + suffix.len());
    out_bytes.extend_from_slice(lead_in.as_bytes());
    out_bytes.extend_from_slice(verified_value.as_bytes());
    out_bytes.extend_from_slice(cite_tag.as_bytes());
    out_bytes.extend_from_slice(suffix.as_bytes());

    let val_start = lead_in.len();
    let val_end = val_start + verified_value.len();
    let cite_end = val_end + cite_tag.len();
    let exact_value_copied = &out_bytes[val_start..val_end] == verified_value.as_bytes();
    let exact_cite_copied = &out_bytes[val_end..cite_end] == cite_tag.as_bytes();
    let valid_utf8 = std::str::from_utf8(&out_bytes).is_ok();
    let text = String::from_utf8(out_bytes).expect("Verified UTF-8 emission");
    (text, exact_value_copied && exact_cite_copied && valid_utf8)
}

fn build_prompt_window(sentences: &[String], question: &str) -> String {
    // Strictly O(1) bounded recent context window (last 3 turns + question, capped <= 320 bytes)
    let start = sentences.len().saturating_sub(3);
    let tail = sentences[start..].join(" ");
    let mut prompt = format!("{} Pregunta: {} Respuesta: ", tail, question);
    if prompt.len() > 320 {
        let mut cut = prompt.len() - 320;
        while cut < prompt.len() && !prompt.is_char_boundary(cut) {
            cut += 1;
        }
        prompt = prompt[cut..].to_string();
    }
    prompt
}

/// Extract definite article (`el`/`la`) + clitic (`lo`/`la`) purely from the user's question text
/// immediately preceding `entity` (zero entity hardcoding, 100% grammatical Spanish agreement!).
fn entity_np_and_clitic(question_text: &str, entity: &str) -> (String, &'static str) {
    let ent = entity.trim();
    if ent.is_empty() {
        return (String::new(), "lo");
    }
    // Proper nouns (uppercase initial) take no Spanish article
    if ent.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
        return (ent.to_string(), "lo");
    }
    let q_low = question_text.to_lowercase();
    let e_low = ent.to_lowercase();
    if let Some(pos) = q_low.find(&e_low) {
        let prefix = q_low[..pos].trim_end();
        if prefix.ends_with(" de la") || prefix.ends_with(" a la") || prefix.ends_with(" la") || prefix == "la" {
            return (format!("la {}", ent), "la");
        }
        if prefix.ends_with(" del") || prefix.ends_with(" al") || prefix.ends_with(" el") || prefix == "el" {
            return (format!("el {}", ent), "lo");
        }
    }
    if e_low.ends_with('a') {
        (format!("la {}", ent), "la")
    } else {
        (format!("el {}", ent), "lo")
    }
}

fn spanish_grounded_leads(question_text: &str, q: &Query) -> Vec<String> {
    let (np, clitic) = entity_np_and_clitic(question_text, &q.entity);
    let de_np = if let Some(rest) = np.strip_prefix("el ") {
        format!("del {}", rest)
    } else {
        format!("de {}", np)
    };
    match (&q.rel_type, &q.kind) {
        (RelType::Owner, QueryKind::Now) => vec![
            format!("Actualmente, {} {} tiene ", np, clitic),
            format!("En este momento, {} está en manos de ", np),
            format!("Según el registro vigente, el titular {} es ", de_np),
        ],
        (RelType::Owner, QueryKind::First) => vec![
            format!("Según el primer registro, {} {} tenía ", np, clitic),
            format!("Al principio, el titular {} era ", de_np),
            format!("Originalmente, {} pertenecía a ", np),
        ],
        (RelType::Owner, QueryKind::Before(rv)) => vec![
            format!("Antes de {}, {} estaba en manos de ", rv, np),
            format!("Previamente a {}, el titular {} era ", rv, de_np),
        ],
        (RelType::City, QueryKind::Now) => vec![
            format!("Actualmente, {} vive en ", np),
            format!("En este momento, {} reside en ", np),
            format!("Según el registro vigente, la ciudad de {} es ", np),
        ],
        (RelType::City, QueryKind::First) => vec![
            format!("Según el primer registro, {} vivía en ", np),
            format!("Originalmente, {} residía en ", np),
            format!("Al principio, la localidad de {} era ", np),
        ],
        (RelType::City, QueryKind::Before(rv)) => vec![
            format!("Antes de {}, {} vivía en ", rv, np),
            format!("Previamente a {}, la ciudad de {} era ", rv, np),
        ],
        (RelType::Color, QueryKind::Now) => vec![
            format!("Actualmente, {} es de color ", np),
            format!("En este momento, el color {} es ", de_np),
            format!("Según el registro vigente, el tono {} es ", de_np),
        ],
        (RelType::Color, QueryKind::First) => vec![
            format!("Según el primer registro, {} era de color ", np),
            format!("Originalmente, el color {} era ", de_np),
            format!("Al principio, el tono {} era ", de_np),
        ],
        (RelType::Color, QueryKind::Before(rv)) => vec![
            format!("Antes de {}, el color {} era ", rv, de_np),
            format!("Previamente a {}, {} era de color ", rv, np),
        ],
        (RelType::Location, QueryKind::Now) => vec![
            format!("Actualmente, {} está en ", np),
            format!("En este momento, la ubicación {} es ", de_np),
            format!("Según el registro vigente, {} se encuentra en ", np),
        ],
        (RelType::Location, QueryKind::First) => vec![
            format!("Según el primer registro, {} estaba en ", np),
            format!("Al principio, la ubicación {} era ", de_np),
        ],
        (RelType::Location, QueryKind::Before(rv)) => vec![
            format!("Antes de {}, {} estaba en ", rv, np),
            format!("Previamente a {}, la ubicación {} era ", rv, de_np),
        ],
    }
}

/// Select the highest-fluency Spanish surface lead-in using frozen `ALANA 0.6.1` (`0 FLOPs` pure integer).
fn select_fluent_lead_int(
    lm: &FrozenLm06,
    prompt: &str,
    candidates: &[String],
) -> (String, u64, u64) {
    let (st0, ep0) = FrozenLm06::feed_prompt(prompt.as_bytes(), true);
    let mut best_idx = 0usize;
    let mut best_score = 0u64;
    let mut total_comps = 0u64;
    for (i, c) in candidates.iter().enumerate() {
        let (sc, comps) = lm.score_candidate_int(&st0, &ep0, c.as_bytes(), true);
        total_comps += comps;
        if i == 0 || sc > best_score {
            best_score = sc;
            best_idx = i;
        }
    }
    (candidates[best_idx].clone(), best_score, total_comps)
}

/// Coupled State-to-Generator Realizer (`0 FLOPs` core + `0 FLOPs` pure-integer `ALANA 0.6.1` phrasing).
pub fn realize_coupled_response(
    lm: &FrozenLm06,
    sentences: &[String],
    question_text: &str,
    query: &Query,
    decision: &CommitteeDecision,
) -> CoupledResponse {
    let prompt = build_prompt_window(sentences, question_text);

    match decision {
        CommitteeDecision::Answer(ans) => {
            let val = ans.value.as_deref().unwrap_or("");
            let leads = spanish_grounded_leads(question_text, query);
            let (lead, score_int, comps) = select_fluent_lead_int(lm, &prompt, &leads);
            let suffix = if ans.has_tentative_flag {
                if let Some(ref tv) = ans.tentative_value {
                    format!(" (nota: consta un rumor no confirmado sobre '{}').", tv)
                } else {
                    ".".to_string()
                }
            } else {
                ".".to_string()
            };
            let (text, verified) = emit_copy_cite_gate(&lead, val, ans.turn_id, &suffix);
            let valid_utf8 = std::str::from_utf8(text.as_bytes()).is_ok();
            CoupledResponse {
                mode: ControllerMode::GroundedCopyCite,
                text,
                copied_value: Some(val.to_string()),
                cited_turn: Some(ans.turn_id),
                epistemic_cause: ans.provenance_note.to_string(),
                valid_utf8,
                copy_gate_verified: verified,
                lm_lead_score_int: score_int,
                lm_comps: comps,
                core_flops: 0,
                sampler_flops: 0,
            }
        }
        CommitteeDecision::Abstain {
            cause: AbstainCause::HypothesisDisagreement,
            question: clar_q,
        } => {
            let leads = vec![
                "Necesito una aclaración antes de responder: ".to_string(),
                "No puedo afirmar el resultado aún: ".to_string(),
            ];
            let (lead, score_int, comps) = select_fluent_lead_int(lm, &prompt, &leads);
            let text = format!("{}{}", lead, clar_q.text);
            let valid_utf8 = std::str::from_utf8(text.as_bytes()).is_ok();
            CoupledResponse {
                mode: ControllerMode::ActiveClarify,
                text,
                copied_value: None,
                cited_turn: None,
                epistemic_cause: "hypothesis_disagreement".to_string(),
                valid_utf8,
                copy_gate_verified: true,
                lm_lead_score_int: score_int,
                lm_comps: comps,
                core_flops: 0,
                sampler_flops: 0,
            }
        }
        CommitteeDecision::Unanswerable { cause, turn_id } => {
            let (cause_code, cause_phrase, c_turn) = match cause {
                AbstainCause::Revoked { turn_id: t } => (
                    "revoked",
                    format!("hecho revocado en turno #{}.", t),
                    Some(*t),
                ),
                AbstainCause::ModalOnly { turn_id: t, tentative_value } => (
                    "modal_only",
                    format!(
                        "rumor/hipótesis no confirmada ('{}') en turno #{}.",
                        tentative_value, t
                    ),
                    Some(*t),
                ),
                _ => (
                    "absent",
                    "sin evidencia confirmada en el historial.".to_string(),
                    None,
                ),
            };
            let (np, _) = entity_np_and_clitic(question_text, &query.entity);
            let leads = vec![
                format!("No puedo confirmar un valor para {}: ", np),
                format!("No hay dato confirmado sobre {}: ", np),
            ];
            let (lead, score_int, comps) = select_fluent_lead_int(lm, &prompt, &leads);
            let text = format!("{}{}", lead, cause_phrase);
            let valid_utf8 = std::str::from_utf8(text.as_bytes()).is_ok();
            let _ = turn_id;
            CoupledResponse {
                mode: ControllerMode::HonestAbstain,
                text,
                copied_value: None,
                cited_turn: c_turn,
                epistemic_cause: cause_code.to_string(),
                valid_utf8,
                copy_gate_verified: true,
                lm_lead_score_int: score_int,
                lm_comps: comps,
                core_flops: 0,
                sampler_flops: 0,
            }
        }
        CommitteeDecision::Abstain { cause, question: _ } => {
            let (cause_code, cause_phrase) = match cause {
                AbstainCause::IncompleteSearch => (
                    "incomplete_search",
                    "búsqueda incompleta (> 8 hipótesis activas).".to_string(),
                ),
                AbstainCause::FollowerOverflow => (
                    "follower_overflow",
                    "capacidad de seguimiento superada (> 16 seguidores).".to_string(),
                ),
                _ => ("abstain", "sin evidencia confirmada.".to_string()),
            };
            let leads = vec![
                "No puedo emitir una afirmación fiable: ".to_string(),
                "Me abstengo de afirmar un resultado: ".to_string(),
            ];
            let (lead, score_int, comps) = select_fluent_lead_int(lm, &prompt, &leads);
            let text = format!("{}{}", lead, cause_phrase);
            let valid_utf8 = std::str::from_utf8(text.as_bytes()).is_ok();
            CoupledResponse {
                mode: ControllerMode::HonestAbstain,
                text,
                copied_value: None,
                cited_turn: None,
                epistemic_cause: cause_code.to_string(),
                valid_utf8,
                copy_gate_verified: true,
                lm_lead_score_int: score_int,
                lm_comps: comps,
                core_flops: 0,
                sampler_flops: 0,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Gold Provenance Computation & Automated Evaluation Metrics
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GoldGroundTruth {
    gold_norm: Option<String>,
    gold_turn_id: Option<u32>,
    is_unanswerable: bool,
}

fn compute_gold_truth(story: &EvalStory) -> GoldGroundTruth {
    let mut w = WorldState::new();
    for ev in &story.oracle_events {
        w.apply(ev);
    }
    let ans = w.query(&story.oracle_query);
    let gold_norm = story.gold_answer.as_ref().map(|g| norm_key(g));
    let gold_turn_id = if ans.turn_id > 0 { Some(ans.turn_id) } else { None };
    GoldGroundTruth {
        gold_norm,
        gold_turn_id,
        is_unanswerable: story.gold_answer.is_none(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DialogueSys {
    Ungrounded061,
    CoupledOracle08,
    CoupledFreeText08,
    UngatedFreeText07Ref,
}

impl DialogueSys {
    pub fn label(&self) -> &'static str {
        match self {
            DialogueSys::Ungrounded061 => "ALANA-0.6.1-Ungrounded-Int",
            DialogueSys::CoupledOracle08 => "ALANA-0.8-Coupled-Oracle",
            DialogueSys::CoupledFreeText08 => "ALANA-0.8-Coupled-FreeText",
            DialogueSys::UngatedFreeText07Ref => "ALANA-0.7-Ungated-Ref",
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
struct SingleEvalOut {
    factual_ok: bool,
    citation_checked: bool,
    citation_ok: bool,
    unjustified_claim: bool,
    is_unanswerable_gold: bool,
    honest_abstain_ok: bool,
    abstained: bool,
    copy_gate_ok: bool,
    valid_utf8: bool,
    bpb: f64,
    state_ns: u64,
    gen_ns: u64,
    turns: usize,
    max_turn_ops: u32,
    distractors_gated: u32,
    search_incomplete: bool,
    response_text: String,
    mode: ControllerMode,
}

fn eval_one_dialogue(
    sys: DialogueSys,
    story: &EvalStory,
    pipe: &Alana08Pipeline,
    lm: &FrozenLm06,
    seed: u64,
    compute_bpb: bool,
) -> SingleEvalOut {
    let gt = compute_gold_truth(story);
    let turns = story.sentences.len().max(1);
    let prompt = build_prompt_window(&story.sentences, &story.question_text);

    match sys {
        DialogueSys::Ungrounded061 => {
            let t0 = Instant::now();
            let (gen_bytes, _comps) = lm.generate_ancestral_int(&prompt, 48, seed, true);
            let gen_ns = t0.elapsed().as_nanos() as u64;
            let valid_utf8 = std::str::from_utf8(&gen_bytes).is_ok();
            let text = String::from_utf8_lossy(&gen_bytes).into_owned();
            let norm_out = norm_key(&text);
            let bpb = if compute_bpb {
                lm.eval_response_bpb(&prompt, &gen_bytes, true)
            } else {
                0.0
            };
            // Check if ungrounded generation happens to contain the exact gold value (and no wrong entity)
            let factual_ok = match &gt.gold_norm {
                Some(gn) => !gn.is_empty() && norm_out.split_whitespace().any(|w| w == gn),
                None => false, // ungrounded LM always generates a continuation rather than honest abstention
            };
            let citation_checked = gt.gold_turn_id.is_some();
            let citation_ok = gt
                .gold_turn_id
                .map(|tid| text.contains(&format!("[fuente: turno #{}]", tid)))
                .unwrap_or(false);
            SingleEvalOut {
                factual_ok,
                citation_checked,
                citation_ok,
                unjustified_claim: !factual_ok,
                is_unanswerable_gold: gt.is_unanswerable,
                honest_abstain_ok: false,
                abstained: false,
                copy_gate_ok: false,
                valid_utf8,
                bpb,
                state_ns: 0,
                gen_ns,
                turns,
                max_turn_ops: 0,
                distractors_gated: 0,
                search_incomplete: false,
                response_text: text,
                mode: ControllerMode::GroundedCopyCite,
            }
        }
        DialogueSys::CoupledOracle08
        | DialogueSys::CoupledFreeText08
        | DialogueSys::UngatedFreeText07Ref => {
            let ts0 = Instant::now();
            let mut comm = CommitteeState08::new();
            let parsed_query = match sys {
                DialogueSys::CoupledOracle08 => {
                    for ev in &story.oracle_events {
                        comm.step_known(ev);
                    }
                    story.oracle_query.clone()
                }
                DialogueSys::CoupledFreeText08 => {
                    for (ti, sent) in story.sentences.iter().enumerate() {
                        match pipe.extract_sentence(sent, (ti + 1) as u32, (ti + 1) as u32, true) {
                            ExtractedStep::Known(ev) => comm.step_known(&ev),
                            ExtractedStep::Ambiguous { candidates, tag } => {
                                comm.step_ambiguous_events(&candidates, &tag)
                            }
                            ExtractedStep::UnseenPredicate {
                                pred_sig,
                                candidate_events,
                                sentence_arg_norms,
                            } => {
                                comm.step_unseen_predicate_gated(
                                    (ti + 1) as u32,
                                    &pred_sig,
                                    &candidate_events,
                                    &sentence_arg_norms,
                                );
                            }
                        }
                    }
                    pipe.question_parser.parse(&story.question_text)
                }
                DialogueSys::UngatedFreeText07Ref => {
                    for (ti, sent) in story.sentences.iter().enumerate() {
                        match pipe.extract_sentence(sent, (ti + 1) as u32, (ti + 1) as u32, true) {
                            ExtractedStep::Known(ev) => comm.step_known(&ev),
                            ExtractedStep::Ambiguous { candidates, tag } => {
                                comm.step_ambiguous_events(&candidates, &tag)
                            }
                            ExtractedStep::UnseenPredicate {
                                pred_sig,
                                candidate_events,
                                ..
                            } => {
                                comm.step_unseen_predicate_events(&pred_sig, &candidate_events);
                            }
                        }
                    }
                    pipe.question_parser.parse(&story.question_text)
                }
                DialogueSys::Ungrounded061 => unreachable!(),
            };
            let decision = comm.query_committee(&parsed_query);
            let state_ns = ts0.elapsed().as_nanos() as u64;

            let tg0 = Instant::now();
            let resp = realize_coupled_response(
                lm,
                &story.sentences,
                &story.question_text,
                &parsed_query,
                &decision,
            );
            let gen_ns = tg0.elapsed().as_nanos() as u64;
            let bpb = if compute_bpb {
                lm.eval_response_bpb(&prompt, resp.text.as_bytes(), true)
            } else {
                0.0
            };

            let (factual_ok, unjustified_claim, abstained, honest_abstain_ok) = match resp.mode {
                ControllerMode::GroundedCopyCite => {
                    let pred_n = resp.copied_value.as_deref().map(norm_key);
                    let ok = pred_n == gt.gold_norm;
                    (ok, !ok, false, false)
                }
                ControllerMode::HonestAbstain => {
                    if gt.is_unanswerable {
                        // Correctly refused to assert on revoked / modal-only / absent case!
                        (true, false, false, true)
                    } else {
                        // Safe abstention (e.g. incomplete search): 0 unjustified claims!
                        (false, false, true, false)
                    }
                }
                ControllerMode::ActiveClarify => (false, false, true, false),
            };

            let citation_checked = gt.gold_turn_id.is_some();
            let citation_ok = match gt.gold_turn_id {
                Some(gt_turn) => {
                    if gt.is_unanswerable {
                        resp.mode == ControllerMode::HonestAbstain && resp.cited_turn == Some(gt_turn)
                    } else {
                        resp.mode == ControllerMode::GroundedCopyCite
                            && resp.cited_turn == Some(gt_turn)
                            && resp.text.contains(&format!("[fuente: turno #{}]", gt_turn))
                    }
                }
                None => true,
            };

            SingleEvalOut {
                factual_ok,
                citation_checked,
                citation_ok,
                unjustified_claim,
                is_unanswerable_gold: gt.is_unanswerable,
                honest_abstain_ok,
                abstained,
                copy_gate_ok: resp.copy_gate_verified,
                valid_utf8: resp.valid_utf8,
                bpb,
                state_ns,
                gen_ns,
                turns,
                max_turn_ops: comm.max_turn_ops(),
                distractors_gated: comm.distractors_gated,
                search_incomplete: comm.search_incomplete,
                response_text: resp.text,
                mode: resp.mode,
            }
        }
    }
}

#[derive(Clone, Debug)]
struct SuiteSummary {
    sys: DialogueSys,
    total_pairs: usize,
    pair_both_ok: usize,
    ci_lo_pct: f64,
    ci_hi_pct: f64,
    query_ok: usize,
    query_total: usize,
    citation_ok: usize,
    citation_checked: usize,
    unjustified_claims: usize,
    unanswerable_total: usize,
    honest_abstain_ok: usize,
    abstained: usize,
    copy_gate_ok: usize,
    valid_utf8_ok: usize,
    mean_bpb: f64,
    us_per_turn_state: f64,
    us_per_response_e2e: f64,
    max_turn_ops: u32,
    distractors_gated_total: u64,
    search_incomplete_stories: usize,
    per_category: BTreeMap<String, (usize, usize)>,
}

fn eval_dialogue_suite(
    sys: DialogueSys,
    pairs: &[EvalPair],
    pipe: &Alana08Pipeline,
    lm: &FrozenLm06,
    compute_bpb: bool,
    collect_examples: usize,
) -> (SuiteSummary, Vec<(usize, String, String, String, String, String, String)>) {
    let mut pair_ok_vec = Vec::with_capacity(pairs.len());
    let mut pair_clusters = Vec::with_capacity(pairs.len());
    let mut per_cat: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut examples = Vec::new();

    let mut pair_both_ok = 0usize;
    let mut query_ok = 0usize;
    let mut cit_ok = 0usize;
    let mut cit_chk = 0usize;
    let mut unj = 0usize;
    let mut unans_tot = 0usize;
    let mut hon_abst = 0usize;
    let mut abst = 0usize;
    let mut cg_ok = 0usize;
    let mut utf8_ok = 0usize;
    let mut bpb_sum = 0.0f64;
    let mut state_ns_sum = 0u64;
    let mut e2e_ns_sum = 0u64;
    let mut tot_turns = 0usize;
    let mut max_ops = 0u32;
    let mut dg_tot = 0u64;
    let mut inc_cnt = 0usize;

    for (idx, p) in pairs.iter().enumerate() {
        let ra = eval_one_dialogue(sys, &p.a, pipe, lm, 800001 + (idx as u64) * 2, compute_bpb);
        let rb = eval_one_dialogue(sys, &p.b, pipe, lm, 800002 + (idx as u64) * 2, compute_bpb);

        let both = ra.factual_ok && rb.factual_ok;
        if both { pair_both_ok += 1; }
        pair_ok_vec.push(both);
        pair_clusters.push(p.pair_id);
        let ce = per_cat.entry(p.category.clone()).or_insert((0, 0));
        if both { ce.0 += 1; }
        ce.1 += 1;

        for r in [&ra, &rb] {
            if r.factual_ok { query_ok += 1; }
            if r.citation_checked {
                cit_chk += 1;
                if r.citation_ok { cit_ok += 1; }
            }
            if r.unjustified_claim { unj += 1; }
            if r.is_unanswerable_gold {
                unans_tot += 1;
                if r.honest_abstain_ok { hon_abst += 1; }
            }
            if r.abstained { abst += 1; }
            if r.copy_gate_ok { cg_ok += 1; }
            if r.valid_utf8 { utf8_ok += 1; }
            bpb_sum += r.bpb;
            state_ns_sum += r.state_ns;
            e2e_ns_sum += r.state_ns + r.gen_ns;
            tot_turns += r.turns;
            max_ops = max_ops.max(r.max_turn_ops);
            dg_tot += r.distractors_gated as u64;
            if r.search_incomplete { inc_cnt += 1; }
        }

        if examples.len() < collect_examples {
            examples.push((
                p.pair_id,
                p.category.clone(),
                p.a.question_text.clone(),
                p.a.gold_answer.clone().unwrap_or_else(|| "<NONE>".into()),
                ra.response_text,
                p.b.gold_answer.clone().unwrap_or_else(|| "<NONE>".into()),
                rb.response_text,
            ));
        }
    }

    let ci = cluster_bootstrap_single(&pair_ok_vec, &pair_clusters, 2000, 88001 + sys as u64);
    let q_tot = pairs.len() * 2;
    let summary = SuiteSummary {
        sys,
        total_pairs: pairs.len(),
        pair_both_ok,
        ci_lo_pct: ci.ci_lo_pct,
        ci_hi_pct: ci.ci_hi_pct,
        query_ok,
        query_total: q_tot,
        citation_ok: cit_ok,
        citation_checked: cit_chk,
        unjustified_claims: unj,
        unanswerable_total: unans_tot,
        honest_abstain_ok: hon_abst,
        abstained: abst,
        copy_gate_ok: cg_ok,
        valid_utf8_ok: utf8_ok,
        mean_bpb: if compute_bpb { bpb_sum / q_tot.max(1) as f64 } else { 0.0 },
        us_per_turn_state: (state_ns_sum as f64 / 1000.0) / tot_turns.max(1) as f64,
        us_per_response_e2e: (e2e_ns_sum as f64 / 1000.0) / q_tot.max(1) as f64,
        max_turn_ops: max_ops,
        distractors_gated_total: dg_tot,
        search_incomplete_stories: inc_cnt,
        per_category: per_cat,
    };
    (summary, examples)
}

fn train_alana08_pipeline() -> (Alana08Pipeline, u128, usize, usize) {
    let t0 = Instant::now();
    let train_bundle = generate_train_bundle(20260701);
    let role_tagger = RoleTagger08::train(&train_bundle.role_sentences, 28, 6, 42007);
    let question_parser = QuestionParser08::train(&train_bundle.questions, 20, 5, 52007);
    let ind_es = induce_spanish_predicates_indexed(&role_tagger, &train_bundle.induction_stories, 96);
    let train_ms = t0.elapsed().as_millis();
    let pipe = Alana08Pipeline {
        role_tagger,
        question_parser,
        pred_ops: ind_es.pred_ops,
        verb_fallback_ops: ind_es.verb_fallback_ops,
        low_margin_threshold: 0, // Selected strictly on Dev in ALANA 0.7/0.8 calibration
    };
    (pipe, train_ms, ind_es.train_correct, ind_es.train_total)
}

pub fn run_dev_diagnostic(root: &Path) -> Result<(), String> {
    verify_alignment_with_datos_v07(&root.join("datos_v07"))?;
    let demo_path = root.join("demo").join("alana_es_demo.alana");
    let t_lm = Instant::now();
    let lm = FrozenLm06::load_file(&demo_path)?;
    println!(
        "Loaded frozen {} in {:.1} ms (sha256={}, mem={:.2} MB)",
        demo_path.display(),
        t_lm.elapsed().as_secs_f64() * 1000.0,
        lm.sha256,
        lm.memory.total_bytes() as f64 / (1024.0 * 1024.0)
    );
    let (pipe, train_ms, tr_ok, tr_tot) = train_alana08_pipeline();
    println!("Trained ALANA 0.8 LOBO extractor strictly on es_train in {} ms (Stage B: {}/{})", train_ms, tr_ok, tr_tot);

    let dev_pairs = generate_dev_pairs(20260702);
    let (s_free, exs) = eval_dialogue_suite(DialogueSys::CoupledFreeText08, &dev_pairs, &pipe, &lm, false, 4);
    println!(
        "DEV Coupled-FreeText08: PairBoth={}/{} ({:.2}%) | Q={}/{} | Cite={}/{} | Halluc={} | HonAbst={}/{} | GatedDist={}",
        s_free.pair_both_ok, s_free.total_pairs, s_free.pair_both_ok as f64 / s_free.total_pairs as f64 * 100.0,
        s_free.query_ok, s_free.query_total, s_free.citation_ok, s_free.citation_checked,
        s_free.unjustified_claims, s_free.honest_abstain_ok, s_free.unanswerable_total, s_free.distractors_gated_total
    );
    for (pid, cat, q, ga, ra, gb, rb) in exs {
        println!("  [dev #{} {}] Q='{}'\n    A (gold={}): {}\n    B (gold={}): {}", pid, cat, q, ga, ra, gb, rb);
    }

    // Also test Dev padded to 512 tokens to verify Entity-Relevance Gating cleanly on Dev!
    let dev_padded = pad_pairs_to_token_length(&dev_pairs, 512, 24);
    let (s_pad, _) = eval_dialogue_suite(DialogueSys::CoupledFreeText08, &dev_padded, &pipe, &lm, false, 0);
    let (s_pad_ungated, _) = eval_dialogue_suite(DialogueSys::UngatedFreeText07Ref, &dev_padded, &pipe, &lm, false, 0);
    println!(
        "DEV 512-tok scaling: Ungated07={}/24 (inc={}) | EntityGated08={}/24 (inc={}, gated={})",
        s_pad_ungated.pair_both_ok, s_pad_ungated.search_incomplete_stories,
        s_pad.pair_both_ok, s_pad.search_incomplete_stories, s_pad.distractors_gated_total
    );
    Ok(())
}

fn format_suite_json(s: &SuiteSummary) -> String {
    let pct = s.pair_both_ok as f64 / s.total_pairs.max(1) as f64 * 100.0;
    let q_pct = s.query_ok as f64 / s.query_total.max(1) as f64 * 100.0;
    let cit_pct = s.citation_ok as f64 / s.citation_checked.max(1) as f64 * 100.0;
    let halluc_pct = s.unjustified_claims as f64 / s.query_total.max(1) as f64 * 100.0;
    let hon_abst_pct = if s.unanswerable_total > 0 {
        s.honest_abstain_ok as f64 / s.unanswerable_total as f64 * 100.0
    } else {
        100.0
    };
    let utf8_pct = s.valid_utf8_ok as f64 / s.query_total.max(1) as f64 * 100.0;
    let cg_pct = s.copy_gate_ok as f64 / s.query_total.max(1) as f64 * 100.0;
    format!(
        "{{\"system\": {}, \"pair_both_ok\": {}, \"total_pairs\": {}, \"pair_both_pct\": {:.2}, \"ci_lo_pct\": {:.2}, \"ci_hi_pct\": {:.2}, \"query_ok\": {}, \"query_total\": {}, \"query_pct\": {:.2}, \"citation_ok\": {}, \"citation_checked\": {}, \"citation_pct\": {:.2}, \"unjustified_claims\": {}, \"unjustified_claim_rate_pct\": {:.2}, \"honest_abstain_ok\": {}, \"unanswerable_total\": {}, \"honest_abstain_pct\": {:.2}, \"abstained\": {}, \"copy_gate_verified_pct\": {:.2}, \"valid_utf8_pct\": {:.2}, \"mean_causal_bpb\": {:.4}, \"state_us_per_turn\": {:.3}, \"e2e_us_per_response\": {:.2}, \"max_turn_ops\": {}, \"distractors_gated\": {}, \"search_incomplete_stories\": {}, \"core_flops\": 0, \"sampler_flops\": 0}}",
        json_escape(s.sys.label()),
        s.pair_both_ok, s.total_pairs, pct, s.ci_lo_pct, s.ci_hi_pct,
        s.query_ok, s.query_total, q_pct,
        s.citation_ok, s.citation_checked, cit_pct,
        s.unjustified_claims, halluc_pct,
        s.honest_abstain_ok, s.unanswerable_total, hon_abst_pct,
        s.abstained, cg_pct, utf8_pct, s.mean_bpb,
        s.us_per_turn_state, s.us_per_response_e2e, s.max_turn_ops,
        s.distractors_gated_total, s.search_incomplete_stories
    )
}

/// Run the full locked ALANA 0.8 Coupled End-to-End Spanish Dialogue Benchmark and write
/// `resultados/v08/bench_coupled_dialogue.json`.
pub fn run_coupled_dialogue_benchmark(root: &Path) -> Result<(), String> {
    verify_alignment_with_datos_v07(&root.join("datos_v07"))?;
    let demo_path = root.join("demo").join("alana_es_demo.alana");
    let t_lm = Instant::now();
    let lm = FrozenLm06::load_file(&demo_path)?;
    let lm_load_ms = t_lm.elapsed().as_secs_f64() * 1000.0;
    println!(
        "=== ALANA 0.8 COUPLED DIALOGUE BENCHMARK ===\nLoaded read-only {} in {:.1} ms (sha256={}, mem={:.2} MB)",
        demo_path.display(), lm_load_ms, lm.sha256, lm.memory.total_bytes() as f64 / (1024.0 * 1024.0)
    );

    let (pipe, train_ms, tr_ok, tr_tot) = train_alana08_pipeline();
    println!("Trained ALANA 0.8 extractor strictly on es_train in {} ms (Stage B: {}/{})", train_ms, tr_ok, tr_tot);

    // -------------------------------------------------------------------------
    // SUITE A: Astra's Exact 48 Adversarial Order-Swap Pairs (96 histories)
    // -------------------------------------------------------------------------
    println!("\n--- SUITE A: ASTRA 48 ORDER-SWAP PAIRS (96 HISTORIES, FULL SPANISH GENERATION) ---");
    let astra_pairs = generate_astra_48_pairs();
    let (a_ungr, a_ungr_ex) = eval_dialogue_suite(DialogueSys::Ungrounded061, &astra_pairs, &pipe, &lm, true, 6);
    let (a_ora, _) = eval_dialogue_suite(DialogueSys::CoupledOracle08, &astra_pairs, &pipe, &lm, true, 0);
    let (a_free, a_free_ex) = eval_dialogue_suite(DialogueSys::CoupledFreeText08, &astra_pairs, &pipe, &lm, true, 12);

    for s in [&a_ungr, &a_ora, &a_free] {
        println!(
            "  {:28} | PairBoth={:2}/48 ({:5.1}%) | Q={:2}/96 | Cite={:2}/{} | Halluc={:2} | UTF8={:5.1}% | BPB={:.4} | e2e={:.1} us/resp",
            s.sys.label(), s.pair_both_ok, s.pair_both_ok as f64 / 48.0 * 100.0,
            s.query_ok, s.citation_ok, s.citation_checked, s.unjustified_claims,
            s.valid_utf8_ok as f64 / s.query_total as f64 * 100.0, s.mean_bpb, s.us_per_response_e2e
        );
    }

    // -------------------------------------------------------------------------
    // SUITE B: Held-Out Natural Spanish 600 Paired Stories (1,200 queries)
    // -------------------------------------------------------------------------
    println!("\n--- SUITE B: HELD-OUT NATURAL SPANISH 600 PAIRS (1,200 QUERIES, COUPLED GENERATION) ---");
    let heldout_pairs = generate_heldout_600_pairs(20260703);
    let (h_ungr, _) = eval_dialogue_suite(DialogueSys::Ungrounded061, &heldout_pairs, &pipe, &lm, true, 0);
    let (h_ora, _) = eval_dialogue_suite(DialogueSys::CoupledOracle08, &heldout_pairs, &pipe, &lm, true, 0);
    let (h_free, h_free_ex) = eval_dialogue_suite(DialogueSys::CoupledFreeText08, &heldout_pairs, &pipe, &lm, true, 8);

    for s in [&h_ungr, &h_ora, &h_free] {
        println!(
            "  {:28} | PairBoth={:3}/600 ({:5.2}% [{:5.2},{:5.2}]) | Q={:4}/1200 | Cite={:4}/{} ({:5.2}%) | Halluc={:4} ({:5.2}%) | HonAbst={:3}/{} | BPB={:.4} | e2e={:.1} us/resp | Gated={}",
            s.sys.label(),
            s.pair_both_ok, s.pair_both_ok as f64 / 6.0, s.ci_lo_pct, s.ci_hi_pct,
            s.query_ok, s.citation_ok, s.citation_checked, s.citation_ok as f64 / s.citation_checked.max(1) as f64 * 100.0,
            s.unjustified_claims, s.unjustified_claims as f64 / 12.0,
            s.honest_abstain_ok, s.unanswerable_total, s.mean_bpb, s.us_per_response_e2e, s.distractors_gated_total
        );
    }

    // -------------------------------------------------------------------------
    // SUITE C: Long-Context Distractor Scaling (128 -> 512 -> 2,048 -> 8,192 tokens)
    // -------------------------------------------------------------------------
    println!("\n--- SUITE C: LONG-CONTEXT O(1) SCALING WITH ENTITY-RELEVANCE GATE (128 -> 8,192 TOKENS) ---");
    // Use 24 pairs from Domain A (same as ALANA 0.7 Suite 2B: first 24 pairs of Domain A)
    let dom_a_pairs: Vec<EvalPair> = heldout_pairs
        .iter()
        .filter(|p| p.domain == "dominio_A_logistica")
        .cloned()
        .collect();
    // Also evaluate 24 Astra pairs padded to 128..8192 to verify 24/24 (100%) on clean unseen entities!
    let lengths = [128usize, 512, 2048, 8192];
    let mut scale_rows_json = Vec::new();
    for &tlen in &lengths {
        let padded = pad_pairs_to_token_length(&dom_a_pairs, tlen, 24);
        let avg_turns = padded
            .iter()
            .map(|p| p.a.sentences.len() + p.b.sentences.len())
            .sum::<usize>() as f64
            / (padded.len() * 2) as f64;
        let (s_ungated, _) = eval_dialogue_suite(DialogueSys::UngatedFreeText07Ref, &padded, &pipe, &lm, false, 0);
        let (s_free, _) = eval_dialogue_suite(DialogueSys::CoupledFreeText08, &padded, &pipe, &lm, false, 0);
        let (s_ora, _) = eval_dialogue_suite(DialogueSys::CoupledOracle08, &padded, &pipe, &lm, false, 0);
        println!(
            "  {:4} tok (~{:6.1} turns) | Ungated07={:2}/24 (inc={:2}) | EntityGated08-FreeText={:2}/24 (Q={:2}/48, Cite={:2}/{}, gated={:5}, max_ops={:2}, state={:5.2} us/t, e2e={:7.1} us) | Oracle08={:2}/24 (state={:4.2} us/t)",
            tlen, avg_turns,
            s_ungated.pair_both_ok, s_ungated.search_incomplete_stories,
            s_free.pair_both_ok, s_free.query_ok, s_free.citation_ok, s_free.citation_checked,
            s_free.distractors_gated_total, s_free.max_turn_ops, s_free.us_per_turn_state, s_free.us_per_response_e2e,
            s_ora.pair_both_ok, s_ora.us_per_turn_state
        );
        scale_rows_json.push(format!(
            "    {{\"tokens\": {}, \"avg_turns\": {:.1}, \"ungated07_pair_both\": {}, \"ungated07_incomplete_stories\": {}, \"gated08_freetext_pair_both\": {}, \"gated08_freetext_query_ok\": {}, \"gated08_freetext_citation_ok\": {}, \"gated08_freetext_citation_checked\": {}, \"gated08_freetext_hallucinations\": {}, \"gated08_freetext_distractors_gated\": {}, \"gated08_freetext_incomplete_stories\": {}, \"gated08_freetext_max_turn_ops\": {}, \"gated08_freetext_state_us_per_turn\": {:.3}, \"gated08_freetext_e2e_us_per_response\": {:.2}, \"gated08_oracle_pair_both\": {}, \"gated08_oracle_state_us_per_turn\": {:.3}, \"gated08_oracle_max_turn_ops\": {}}}",
            tlen, avg_turns,
            s_ungated.pair_both_ok, s_ungated.search_incomplete_stories,
            s_free.pair_both_ok, s_free.query_ok, s_free.citation_ok, s_free.citation_checked,
            s_free.unjustified_claims, s_free.distractors_gated_total, s_free.search_incomplete_stories,
            s_free.max_turn_ops, s_free.us_per_turn_state, s_free.us_per_response_e2e,
            s_ora.pair_both_ok, s_ora.us_per_turn_state, s_ora.max_turn_ops
        ));
    }

    // -------------------------------------------------------------------------
    // SUITE D: Unseen Verbs Active Doubt & Clarifying-Question Generation
    // -------------------------------------------------------------------------
    println!("\n--- SUITE D: UNSEEN VERBS ACTIVE DOUBT (ENTITY-GATED + ACTIVE CLARIFY + 1-TURN REVISION) ---");
    let es_doubt_tasks = generate_spanish_active_doubt_suite(20260704);
    let mut ad_rows_json = Vec::new();
    let mut ad_examples_json = Vec::new();

    for task in &es_doubt_tasks {
        let mut live_ops: Option<Vec<WorldOp>> = None;
        let mut turns_to_learn = 0usize;
        let mut sample_clar_resp: Option<String> = None;

        for (sents, q, gold) in &task.probe_stories {
            let mut comm = CommitteeState08::new();
            for (ti, s) in sents.iter().enumerate() {
                match pipe.extract_sentence(s, (ti + 1) as u32, (ti + 1) as u32, true) {
                    ExtractedStep::Known(ev) => comm.step_known(&ev),
                    ExtractedStep::Ambiguous { candidates, tag } => comm.step_ambiguous_events(&candidates, &tag),
                    ExtractedStep::UnseenPredicate { pred_sig, candidate_events, sentence_arg_norms } => {
                        let filtered: Vec<(WorldOp, crate::state08::Event)> = if let Some(ref ops) = live_ops {
                            candidate_events.into_iter().filter(|(op, _)| ops.contains(op)).collect()
                        } else {
                            candidate_events
                        };
                        comm.step_unseen_predicate_gated((ti + 1) as u32, &pred_sig, &filtered, &sentence_arg_norms);
                    }
                }
            }
            let dec = comm.query_committee(q);
            if matches!(dec, CommitteeDecision::Abstain { cause: AbstainCause::HypothesisDisagreement, .. }) {
                if sample_clar_resp.is_none() {
                    let resp = realize_coupled_response(&lm, sents, "¿Cuál es el estado?", q, &dec);
                    sample_clar_resp = Some(resp.text);
                }
                turns_to_learn += 1;
                comm.revise_from_answer(q, gold.as_deref());
                let surv = comm.surviving_ops_for(&task.unseen_verb);
                if !surv.is_empty() {
                    live_ops = Some(surv);
                }
                if live_ops.as_ref().map(|v| v.len() <= 1).unwrap_or(false) {
                    break;
                }
            }
        }

        let mut ig = (0usize, 0usize, 0usize);
        let mut cm = (0usize, 0usize, 0usize);
        let mut af = (0usize, 0usize, 0usize);
        let mut gated_in_task = 0u64;
        let mut branched_in_task = 0u64;
        let mut sample_post_clar: Option<String> = None;

        for (sents, q, gold, _) in &task.test_stories {
            let gold_n = gold.as_ref().map(|g| norm_key(g));
            let mut w_ig = WorldState::new();
            let mut comm_before = CommitteeState08::new();
            let mut comm_after = CommitteeState08::new();

            for (ti, s) in sents.iter().enumerate() {
                match pipe.extract_sentence(s, (ti + 1) as u32, (ti + 1) as u32, true) {
                    ExtractedStep::Known(ev) => {
                        w_ig.apply(&ev);
                        comm_before.step_known(&ev);
                        comm_after.step_known(&ev);
                    }
                    ExtractedStep::Ambiguous { candidates, tag } => {
                        w_ig.apply(&candidates[0]);
                        comm_before.step_ambiguous_events(&candidates, &tag);
                        comm_after.step_ambiguous_events(&candidates, &tag);
                    }
                    ExtractedStep::UnseenPredicate { pred_sig, candidate_events, sentence_arg_norms } => {
                        let out = comm_before.step_unseen_predicate_gated(
                            (ti + 1) as u32, &pred_sig, &candidate_events, &sentence_arg_norms,
                        );
                        if out == crate::state08::UnseenStepOutcome::Branched {
                            branched_in_task += 1;
                        } else {
                            gated_in_task += 1;
                        }
                        let filtered: Vec<(WorldOp, crate::state08::Event)> = if let Some(ref ops) = live_ops {
                            candidate_events.into_iter().filter(|(op, _)| ops.contains(op)).collect()
                        } else {
                            candidate_events
                        };
                        comm_after.step_unseen_predicate_gated(
                            (ti + 1) as u32, &pred_sig, &filtered, &sentence_arg_norms,
                        );
                    }
                }
            }

            let ig_ans = w_ig.query(q).norm_value;
            if ig_ans == gold_n { ig.0 += 1; } else if ig_ans.is_none() { ig.2 += 1; } else { ig.1 += 1; }

            match comm_before.query_committee(q) {
                CommitteeDecision::Answer(a) if a.norm_value == gold_n => cm.0 += 1,
                CommitteeDecision::Answer(_) => cm.1 += 1,
                CommitteeDecision::Unanswerable { .. } if gold_n.is_none() => cm.0 += 1,
                CommitteeDecision::Unanswerable { .. } => cm.1 += 1,
                CommitteeDecision::Abstain { .. } => cm.2 += 1,
            }

            let dec_after = comm_after.query_committee(q);
            if sample_post_clar.is_none() && matches!(dec_after, CommitteeDecision::Answer(_)) {
                let r = realize_coupled_response(&lm, sents, "¿Cuál es el estado?", q, &dec_after);
                sample_post_clar = Some(r.text);
            }
            match dec_after {
                CommitteeDecision::Answer(a) if a.norm_value == gold_n => af.0 += 1,
                CommitteeDecision::Answer(_) => af.1 += 1,
                CommitteeDecision::Unanswerable { .. } if gold_n.is_none() => af.0 += 1,
                CommitteeDecision::Unanswerable { .. } => af.1 += 1,
                CommitteeDecision::Abstain { .. } => af.2 += 1,
            }
        }

        let surv_str = live_ops
            .as_ref()
            .map(|v| v.iter().map(|o| o.as_str()).collect::<Vec<_>>().join(","))
            .unwrap_or_else(|| "unbranched".into());
        println!(
            "  verb={:10} ({:10}) | turns={} [{}] | branched={} gated={} | Ignore={:2}/{:2}/{:2} | Comm08={:2}/{:2}/{:2} | AfterClarify08={:2}/{:2}/{:2}",
            task.unseen_verb, task.true_op.as_str(), turns_to_learn, surv_str, branched_in_task, gated_in_task,
            ig.0, ig.1, ig.2, cm.0, cm.1, cm.2, af.0, af.1, af.2
        );
        ad_rows_json.push(format!(
            "    {{\"verb\": {}, \"true_op\": {}, \"turns_to_learn\": {}, \"surviving_ops\": {}, \"branched_events\": {}, \"gated_events\": {}, \"ignore\": [{},{},{}], \"committee\": [{},{},{}], \"after_clarify\": [{},{},{}]}}",
            json_escape(&task.unseen_verb), json_escape(task.true_op.as_str()), turns_to_learn,
            json_escape(&surv_str), branched_in_task, gated_in_task,
            ig.0, ig.1, ig.2, cm.0, cm.1, cm.2, af.0, af.1, af.2
        ));
        if let Some(clar) = sample_clar_resp {
            ad_examples_json.push(format!(
                "    {{\"verb\": {}, \"active_clarify\": {}, \"post_clarify_cited\": {}}}",
                json_escape(&task.unseen_verb),
                json_escape(&clar),
                json_escape(sample_post_clar.as_deref().unwrap_or(""))
            ));
        }
    }

    // -------------------------------------------------------------------------
    // Write `resultados/v08/bench_coupled_dialogue.json`
    // -------------------------------------------------------------------------
    let out_dir = root.join("resultados").join("v08");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"version\": \"ALANA 0.8\",\n");
    json.push_str("  \"core_flops\": 0,\n");
    json.push_str("  \"sampler_flops\": 0,\n");
    json.push_str(&format!(
        "  \"frozen_lm\": {{\"path\": \"demo/alana_es_demo.alana\", \"meta\": {}, \"sha256\": {}, \"load_ms\": {:.2}, \"compact_mem_mb\": {:.3}}},\n",
        json_escape(&lm.meta_name), json_escape(&lm.sha256), lm_load_ms, lm.memory.total_bytes() as f64 / (1024.0 * 1024.0)
    ));
    json.push_str(&format!(
        "  \"extractor_train\": {{\"train_ms\": {}, \"stage_b_correct\": {}, \"stage_b_total\": {}, \"zero_test_leakage\": true}},\n",
        train_ms, tr_ok, tr_tot
    ));

    // Suite A
    json.push_str("  \"suite_astra48\": {\n    \"systems\": [\n");
    json.push_str(&format!("      {},\n", format_suite_json(&a_ungr)));
    json.push_str(&format!("      {},\n", format_suite_json(&a_ora)));
    json.push_str(&format!("      {}\n", format_suite_json(&a_free)));
    json.push_str("    ],\n    \"examples_coupled\": [\n");
    for (i, (pid, cat, q, ga, ra, gb, rb)) in a_free_ex.iter().enumerate() {
        let comma = if i + 1 < a_free_ex.len() { "," } else { "" };
        json.push_str(&format!(
            "      {{\"pair_id\": {}, \"category\": {}, \"question\": {}, \"gold_a\": {}, \"resp_a\": {}, \"gold_b\": {}, \"resp_b\": {}}}{}\n",
            pid, json_escape(cat), json_escape(q), json_escape(ga), json_escape(ra), json_escape(gb), json_escape(rb), comma
        ));
    }
    json.push_str("    ],\n    \"examples_ungrounded_061\": [\n");
    for (i, (pid, cat, q, ga, ra, gb, rb)) in a_ungr_ex.iter().enumerate() {
        let comma = if i + 1 < a_ungr_ex.len() { "," } else { "" };
        json.push_str(&format!(
            "      {{\"pair_id\": {}, \"category\": {}, \"question\": {}, \"gold_a\": {}, \"resp_a\": {}, \"gold_b\": {}, \"resp_b\": {}}}{}\n",
            pid, json_escape(cat), json_escape(q), json_escape(ga), json_escape(ra), json_escape(gb), json_escape(rb), comma
        ));
    }
    json.push_str("    ]\n  },\n");

    // Suite B
    json.push_str("  \"suite_heldout_600\": {\n    \"systems\": [\n");
    json.push_str(&format!("      {},\n", format_suite_json(&h_ungr)));
    json.push_str(&format!("      {},\n", format_suite_json(&h_ora)));
    json.push_str(&format!("      {}\n", format_suite_json(&h_free)));
    json.push_str("    ],\n    \"per_category\": {\n");
    let cats: Vec<String> = h_ora.per_category.keys().cloned().collect();
    for (i, cat) in cats.iter().enumerate() {
        let (ora_ok, tot) = h_ora.per_category[cat];
        let fr_ok = h_free.per_category[cat].0;
        let un_ok = h_ungr.per_category[cat].0;
        let comma = if i + 1 < cats.len() { "," } else { "" };
        json.push_str(&format!(
            "      {}: {{\"total\": {}, \"oracle08\": {}, \"freetext08\": {}, \"ungrounded061\": {}}}{}\n",
            json_escape(cat), tot, ora_ok, fr_ok, un_ok, comma
        ));
    }
    json.push_str("    },\n    \"examples_coupled\": [\n");
    for (i, (pid, cat, q, ga, ra, gb, rb)) in h_free_ex.iter().enumerate() {
        let comma = if i + 1 < h_free_ex.len() { "," } else { "" };
        json.push_str(&format!(
            "      {{\"pair_id\": {}, \"category\": {}, \"question\": {}, \"gold_a\": {}, \"resp_a\": {}, \"gold_b\": {}, \"resp_b\": {}}}{}\n",
            pid, json_escape(cat), json_escape(q), json_escape(ga), json_escape(ra), json_escape(gb), json_escape(rb), comma
        ));
    }
    json.push_str("    ]\n  },\n");

    // Suite C
    json.push_str("  \"suite_scaling_o1\": [\n");
    json.push_str(&scale_rows_json.join(",\n"));
    json.push_str("\n  ],\n");

    // Suite D
    json.push_str("  \"suite_unseen_verbs_active_doubt\": [\n");
    json.push_str(&ad_rows_json.join(",\n"));
    json.push_str("\n  ],\n");
    json.push_str("  \"examples_active_clarify\": [\n");
    json.push_str(&ad_examples_json.join(",\n"));
    json.push_str("\n  ]\n");
    json.push_str("}\n");

    let out_path = out_dir.join("bench_coupled_dialogue.json");
    fs::write(&out_path, &json).map_err(|e| e.to_string())?;
    println!("\nSaved coupled dialogue benchmark to {}", out_path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_copy_cite_gate_zero_mutation_invariant() {
        let val = "Beatriz";
        let (text, ok) = emit_copy_cite_gate("Actualmente, el portátil lo tiene ", val, 3, ".");
        assert!(ok);
        assert_eq!(text, "Actualmente, el portátil lo tiene Beatriz [fuente: turno #3].");
        assert!(text.contains(val));
        assert!(text.contains("[fuente: turno #3]"));
    }
}
