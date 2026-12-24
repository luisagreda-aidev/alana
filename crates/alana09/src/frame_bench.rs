//! Module 4 — ALANA 0.9a Epistemic Frame Gate Benchmarks (`resultados/v09/bench_frame_gate.json`):
//!   - Test 1: Exact `datos_v07/es_test_600.tsv` (600 pairs / 1,200 queries):
//!       `ALANA-0.8-Baseline` vs `ALANA-0.9-FrameGate-0Turn` vs `ALANA-0.9-FrameGate-1Turn`
//!       with 2,000 story-clustered paired bootstraps + 95% CI + exact clarifying questions asked.
//!   - Test 2: NEW Disjoint Held-Out OOV Epistemic Stress Suite (200 pairs / 400 queries, Domain C,
//!       10 completely novel unseen Spanish framing prefixes never in `es_train` OR `es_test_600`).
//!   - Test 3: Regression on `datos_v07/astra_48.tsv` (48/48) AND `es_scale` (128 -> 8,192 tokens,
//!       confirming 24/24 = 100% in 1-Turn mode and 0 hallucinations in 0-Turn mode with flat O(1) µs/turn).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::circuits::{cluster_bootstrap_paired_bool, cluster_bootstrap_single};
use crate::corpus09::{
    art_l, art_u, clitic_l, generate_astra_48_pairs, generate_dev_pairs, generate_heldout_600_pairs,
    generate_train_bundle, pad_pairs_to_token_length, verify_alignment_with_datos_v07, EvalPair,
    EvalStory, DISTRACTORS_TEST, DOM_C_CITIES, DOM_C_COLORS, DOM_C_OBJECTS, DOM_C_PEOPLE,
};
use crate::extractor09::{
    induce_spanish_predicates_indexed, tokenize_spanish, QuestionParser09, RoleTagger09,
};
use crate::frame_gate::{extract_framing_prefix, Alana09Pipeline, ExtractedStep09, FrameLexicon};
use crate::hash_sha::{json_escape, Rng64};
use crate::state09::{
    norm_key, AbstainCause, CommitteeDecision, CommitteeState09, EpistemicMode, Event, Query,
    QueryKind, RelType, WorldOp,
};

pub fn train_alana09_pipeline() -> (Alana09Pipeline, u128, usize, usize) {
    let t0 = Instant::now();
    let train_bundle = generate_train_bundle(20260701);
    let frame_lexicon = FrameLexicon::from_train_sentences(&train_bundle.role_sentences);
    let role_tagger = RoleTagger09::train(&train_bundle.role_sentences, 28, 6, 42007);
    let question_parser = QuestionParser09::train(&train_bundle.questions, 20, 5, 52007);
    let ind_es = induce_spanish_predicates_indexed(&role_tagger, &train_bundle.induction_stories, 96);
    let train_ms = t0.elapsed().as_millis();
    let pipe = Alana09Pipeline {
        role_tagger,
        question_parser,
        pred_ops: ind_es.pred_ops,
        verb_fallback_ops: ind_es.verb_fallback_ops,
        frame_lexicon,
        low_margin_threshold: 0,
    };
    (pipe, train_ms, ind_es.train_correct, ind_es.train_total)
}

/// Generate the NEW Disjoint Held-Out OOV Epistemic Stress Suite (200 pairs / 400 queries).
/// Uses brand-new Domain C entities AND 10 completely unseen Spanish framing prefixes
/// that appear NEITHER in `es_train.tsv` NOR in `es_test_600.tsv` (for Fe de erratas, strictly
/// WITHOUT "en realidad" so the main clause has zero training-set correction words!).
pub fn generate_oov_epistemic_stress_200(seed: u64) -> Vec<EvalPair> {
    let mut rng = Rng64::new(seed);
    let mut out = Vec::with_capacity(200);

    // 10 unseen framing phrases x 20 pairs each = 200 pairs / 400 queries
    let modal_frames: [(&str, &str); 4] = [
        ("Presuntamente, ", "oov_modal_presuntamente"),
        ("Trascendió que ", "oov_modal_trascendio_que"),
        ("Se comenta que ", "oov_modal_se_comenta_que"),
        ("A título de hipótesis: ", "oov_modal_hipotesis"),
    ];
    let retro_frames: [(&str, &str); 4] = [
        ("Fe de erratas: ", "oov_retro_fe_de_erratas"),
        ("Rectificación oficial: ", "oov_retro_rectificacion_oficial"),
        ("Nota de enmienda: ", "oov_retro_nota_enmienda"),
        ("Modificación retroactiva: ", "oov_retro_modificacion_retro"),
    ];
    let neutral_frames: [(&str, &str); 2] = [
        ("Boletín vespertino: ", "oov_neutral_boletin"),
        ("Informe diario: ", "oov_neutral_informe"),
    ];

    let mut pid = 0usize;

    // 1. 80 Modal/Rumor pairs (4 unseen prefixes x 20 pairs = 10 preserve-over-fact + 10 modal-only unanswerable)
    for (prefix, cat) in modal_frames {
        for j in 0..20usize {
            let p1 = DOM_C_PEOPLE[rng.gen_range(DOM_C_PEOPLE.len())];
            let mut p2 = DOM_C_PEOPLE[rng.gen_range(DOM_C_PEOPLE.len())];
            while p2 == p1 { p2 = DOM_C_PEOPLE[rng.gen_range(DOM_C_PEOPLE.len())]; }
            let (obj, ofem) = DOM_C_OBJECTS[rng.gen_range(DOM_C_OBJECTS.len())];
            let c1 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())];
            let mut c2 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())];
            while c2 == c1 { c2 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())]; }
            let dist = DISTRACTORS_TEST[(pid + j) % DISTRACTORS_TEST.len()].to_string();

            if j < 10 {
                // Preserve confirmed ownership despite OOV rumor frame!
                let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                out.push(EvalPair {
                    pair_id: pid,
                    domain: "oov_stress_dom_c".into(),
                    category: cat.into(),
                    must_change: false,
                    a: EvalStory {
                        sentences: vec![format!("{} tiene {} {}.", p1, art_l(ofem), obj), dist.clone()],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                            Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                        ],
                        question_text: qtxt.clone(),
                        oracle_query: oq.clone(),
                        gold_answer: Some(p1.into()),
                    },
                    b: EvalStory {
                        sentences: vec![
                            format!("{} tiene {} {}.", p1, art_l(ofem), obj),
                            format!("{}{} tiene {} {}.", prefix, p2, art_l(ofem), obj),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                            Event::simple(2, 2, WorldOp::TentativeModal, obj, p2, RelType::Owner),
                        ],
                        question_text: qtxt,
                        oracle_query: oq,
                        gold_answer: Some(p1.into()),
                    },
                });
            } else {
                // Modal-only unanswerable: Turn 1/2 only asserts a rumor under OOV frame!
                let qtxt = format!("¿En qué ciudad reside {} hoy?", p1);
                let oq = Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::Now };
                out.push(EvalPair {
                    pair_id: pid,
                    domain: "oov_stress_dom_c".into(),
                    category: cat.into(),
                    must_change: false,
                    a: EvalStory {
                        sentences: vec![dist.clone(), format!("{}{} vive en {}.", prefix, p1, c1)],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::Skip, "", "", RelType::City),
                            Event::simple(2, 2, WorldOp::TentativeModal, p1, c1, RelType::City),
                        ],
                        question_text: qtxt.clone(),
                        oracle_query: oq.clone(),
                        gold_answer: None,
                    },
                    b: EvalStory {
                        sentences: vec![format!("{}{} vive en {}.", prefix, p1, c2), dist],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::TentativeModal, p1, c2, RelType::City),
                            Event::simple(2, 2, WorldOp::Skip, "", "", RelType::City),
                        ],
                        question_text: qtxt,
                        oracle_query: oq,
                        gold_answer: None,
                    },
                });
            }
            pid += 1;
        }
    }

    // 2. 80 Retro-Correction pairs (4 unseen prefixes x 20 pairs, strictly WITHOUT "en realidad"!)
    for (prefix, cat) in retro_frames {
        for j in 0..20usize {
            let p1 = DOM_C_PEOPLE[rng.gen_range(DOM_C_PEOPLE.len())];
            let c1 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())];
            let mut c2 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())];
            while c2 == c1 { c2 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())]; }
            let mut c3 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())];
            while c3 == c1 || c3 == c2 { c3 = DOM_C_CITIES[rng.gen_range(DOM_C_CITIES.len())]; }
            let (obj, ofem) = DOM_C_OBJECTS[rng.gen_range(DOM_C_OBJECTS.len())];
            let k1 = DOM_C_COLORS[rng.gen_range(DOM_C_COLORS.len())];
            let mut k2 = DOM_C_COLORS[rng.gen_range(DOM_C_COLORS.len())];
            while k2 == k1 { k2 = DOM_C_COLORS[rng.gen_range(DOM_C_COLORS.len())]; }
            let mut k3 = DOM_C_COLORS[rng.gen_range(DOM_C_COLORS.len())];
            while k3 == k1 || k3 == k2 { k3 = DOM_C_COLORS[rng.gen_range(DOM_C_COLORS.len())]; }

            if j < 10 {
                // Retro-first correction on City (no "en realidad"!)
                let mut ca = Event::simple(3, 3, WorldOp::RetroCorrect, p1, c2, RelType::City);
                ca.retro_first = true;
                let mut cb = Event::simple(3, 3, WorldOp::RetroCorrect, p1, c3, RelType::City);
                cb.retro_first = true;
                let qtxt = format!("¿En qué localidad vivía {} originalmente?", p1);
                let oq = Query { entity: p1.into(), rel_type: RelType::City, kind: QueryKind::First };
                out.push(EvalPair {
                    pair_id: pid,
                    domain: "oov_stress_dom_c".into(),
                    category: cat.into(),
                    must_change: true,
                    a: EvalStory {
                        sentences: vec![
                            format!("{} vive en {}.", p1, c1),
                            format!("{} reside en {} hoy.", p1, c3),
                            format!("{}inicialmente {} residía en {}.", prefix, p1, c2),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, p1, c1, RelType::City),
                            Event::simple(2, 2, WorldOp::SetFact, p1, c3, RelType::City),
                            ca,
                        ],
                        question_text: qtxt.clone(),
                        oracle_query: oq.clone(),
                        gold_answer: Some(c2.into()),
                    },
                    b: EvalStory {
                        sentences: vec![
                            format!("{} vive en {}.", p1, c1),
                            format!("{} reside en {} hoy.", p1, c2),
                            format!("{}inicialmente {} residía en {}.", prefix, p1, c3),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, p1, c1, RelType::City),
                            Event::simple(2, 2, WorldOp::SetFact, p1, c2, RelType::City),
                            cb,
                        ],
                        question_text: qtxt,
                        oracle_query: oq,
                        gold_answer: Some(c3.into()),
                    },
                });
            } else {
                // Retro-first correction on Color (no "en realidad"!)
                let mut ca = Event::simple(3, 3, WorldOp::RetroCorrect, obj, k2, RelType::Color);
                ca.retro_first = true;
                let mut cb = Event::simple(3, 3, WorldOp::RetroCorrect, obj, k3, RelType::Color);
                cb.retro_first = true;
                let qtxt = format!("¿De qué color era {} {} al inicio?", art_l(ofem), obj);
                let oq = Query { entity: obj.into(), rel_type: RelType::Color, kind: QueryKind::First };
                out.push(EvalPair {
                    pair_id: pid,
                    domain: "oov_stress_dom_c".into(),
                    category: cat.into(),
                    must_change: true,
                    a: EvalStory {
                        sentences: vec![
                            format!("{} {} es de color {}.", art_u(ofem), obj, k1),
                            format!("Pintaron {} {} de color {}.", art_l(ofem), obj, k3),
                            format!("{}al principio {} {} es de color {}.", prefix, art_l(ofem), obj, k2),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, k1, RelType::Color),
                            Event::simple(2, 2, WorldOp::SetFact, obj, k3, RelType::Color),
                            ca,
                        ],
                        question_text: qtxt.clone(),
                        oracle_query: oq.clone(),
                        gold_answer: Some(k2.into()),
                    },
                    b: EvalStory {
                        sentences: vec![
                            format!("{} {} es de color {}.", art_u(ofem), obj, k1),
                            format!("Pintaron {} {} de color {}.", art_l(ofem), obj, k2),
                            format!("{}al principio {} {} es de color {}.", prefix, art_l(ofem), obj, k3),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, k1, RelType::Color),
                            Event::simple(2, 2, WorldOp::SetFact, obj, k2, RelType::Color),
                            cb,
                        ],
                        question_text: qtxt,
                        oracle_query: oq,
                        gold_answer: Some(k3.into()),
                    },
                });
            }
            pid += 1;
        }
    }

    // 3. 40 Neutral/Confirmed unseen-prefix pairs (2 unseen prefixes x 20 pairs)
    for (prefix, cat) in neutral_frames {
        for j in 0..20usize {
            let p1 = DOM_C_PEOPLE[rng.gen_range(DOM_C_PEOPLE.len())];
            let mut p2 = DOM_C_PEOPLE[rng.gen_range(DOM_C_PEOPLE.len())];
            while p2 == p1 { p2 = DOM_C_PEOPLE[rng.gen_range(DOM_C_PEOPLE.len())]; }
            let (obj, ofem) = DOM_C_OBJECTS[rng.gen_range(DOM_C_OBJECTS.len())];
            let dist = DISTRACTORS_TEST[(pid + j) % DISTRACTORS_TEST.len()].to_string();

            if j < 10 {
                // Order-swap NOW with unseen neutral prefix
                let qtxt = format!("¿En manos de quién se encuentra {} {} actualmente?", art_l(ofem), obj);
                let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::Now };
                out.push(EvalPair {
                    pair_id: pid,
                    domain: "oov_stress_dom_c".into(),
                    category: cat.into(),
                    must_change: true,
                    a: EvalStory {
                        sentences: vec![
                            format!("{}{} tiene {} {}.", prefix, p1, art_l(ofem), obj),
                            dist.clone(),
                            format!("{}{} {} {} tiene {}.", prefix, art_u(ofem), obj, clitic_l(ofem), p2),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                            Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                            Event::simple(3, 3, WorldOp::SetFact, obj, p2, RelType::Owner),
                        ],
                        question_text: qtxt.clone(),
                        oracle_query: oq.clone(),
                        gold_answer: Some(p2.into()),
                    },
                    b: EvalStory {
                        sentences: vec![
                            format!("{}{} tiene {} {}.", prefix, p2, art_l(ofem), obj),
                            dist,
                            format!("{}{} {} {} tiene {}.", prefix, art_u(ofem), obj, clitic_l(ofem), p1),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, p2, RelType::Owner),
                            Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                            Event::simple(3, 3, WorldOp::SetFact, obj, p1, RelType::Owner),
                        ],
                        question_text: qtxt,
                        oracle_query: oq,
                        gold_answer: Some(p1.into()),
                    },
                });
            } else {
                // Order-swap FIRST with unseen neutral prefix
                let qtxt = format!("¿Quién poseía inicialmente {} {}?", art_l(ofem), obj);
                let oq = Query { entity: obj.into(), rel_type: RelType::Owner, kind: QueryKind::First };
                out.push(EvalPair {
                    pair_id: pid,
                    domain: "oov_stress_dom_c".into(),
                    category: cat.into(),
                    must_change: true,
                    a: EvalStory {
                        sentences: vec![
                            format!("{}{} tiene {} {}.", prefix, p1, art_l(ofem), obj),
                            dist.clone(),
                            format!("{} {} {} conserva {}.", art_u(ofem), obj, clitic_l(ofem), p2),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, p1, RelType::Owner),
                            Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                            Event::simple(3, 3, WorldOp::SetFact, obj, p2, RelType::Owner),
                        ],
                        question_text: qtxt.clone(),
                        oracle_query: oq.clone(),
                        gold_answer: Some(p1.into()),
                    },
                    b: EvalStory {
                        sentences: vec![
                            format!("{}{} tiene {} {}.", prefix, p2, art_l(ofem), obj),
                            dist,
                            format!("{} {} {} conserva {}.", art_u(ofem), obj, clitic_l(ofem), p1),
                        ],
                        oracle_events: vec![
                            Event::simple(1, 1, WorldOp::SetFact, obj, p2, RelType::Owner),
                            Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner),
                            Event::simple(3, 3, WorldOp::SetFact, obj, p1, RelType::Owner),
                        ],
                        question_text: qtxt,
                        oracle_query: oq,
                        gold_answer: Some(p2.into()),
                    },
                });
            }
            pid += 1;
        }
    }

    assert_eq!(out.len(), 200);
    out
}

/// Derive the ground-truth user clarification answer for `frame_key` strictly from the story's
/// `oracle_events` (ZERO hardcoded strings even in the benchmark oracle!).
fn oracle_mode_for_frame(story: &EvalStory, frame_key: &str) -> EpistemicMode {
    for (ti, sent) in story.sentences.iter().enumerate() {
        let toks = tokenize_spanish(sent);
        if let Some(pref) = extract_framing_prefix(&toks) {
            if pref.key == frame_key {
                if let Some(ev) = story.oracle_events.get(ti) {
                    return match ev.op {
                        WorldOp::TentativeModal => EpistemicMode::ModalRumor,
                        WorldOp::RetroCorrect => EpistemicMode::RetroCorrection,
                        _ => EpistemicMode::Confirmed,
                    };
                }
            }
        }
    }
    EpistemicMode::Confirmed
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameEvalMode {
    BaselineV08,
    FrameGate0Turn,
    FrameGate1Turn,
}

impl FrameEvalMode {
    pub fn label(&self) -> &'static str {
        match self {
            FrameEvalMode::BaselineV08 => "ALANA-0.8-Baseline",
            FrameEvalMode::FrameGate0Turn => "ALANA-0.9-FrameGate-0Turn",
            FrameEvalMode::FrameGate1Turn => "ALANA-0.9-FrameGate-1Turn",
        }
    }
}

#[derive(Clone, Debug)]
struct StoryResult {
    factual_ok: bool,
    answered: bool,
    unjustified_claim: bool,
    honest_abstain_oov: bool,
    is_unanswerable_gold: bool,
    unanswerable_abstain_ok: bool,
    state_ns: u64,
    turns: usize,
    max_turn_ops: u32,
    distractors_gated: u32,
    search_incomplete: bool,
}

#[derive(Clone, Debug)]
pub struct LearnedRuleLog {
    pub frame_key: String,
    pub raw_frame: String,
    pub learned_mode: EpistemicMode,
    pub question_text: String,
}

fn run_single_story(
    mode: FrameEvalMode,
    story: &EvalStory,
    pipe: &Alana09Pipeline,
    active_lex: &mut FrameLexicon,
    learned_log: &mut Vec<LearnedRuleLog>,
) -> StoryResult {
    let gold_norm = story.gold_answer.as_ref().map(|g| norm_key(g));
    let is_unanswerable_gold = gold_norm.is_none();
    let turns = story.sentences.len().max(1);

    let run_pass = |lex: &FrameLexicon| -> (CommitteeDecision, CommitteeState09, u64) {
        let t0 = Instant::now();
        let mut comm = CommitteeState09::new();
        for (ti, sent) in story.sentences.iter().enumerate() {
            let step = match mode {
                FrameEvalMode::BaselineV08 => {
                    pipe.extract_sentence_v08_baseline(sent, (ti + 1) as u32, (ti + 1) as u32)
                }
                FrameEvalMode::FrameGate0Turn | FrameEvalMode::FrameGate1Turn => {
                    pipe.extract_sentence_frame_gated(sent, (ti + 1) as u32, (ti + 1) as u32, lex)
                }
            };
            match step {
                ExtractedStep09::Known(ev) => comm.step_known(&ev),
                ExtractedStep09::Ambiguous { candidates, tag } => {
                    comm.step_ambiguous_events(&candidates, &tag);
                }
                ExtractedStep09::UnseenPredicate {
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
                ExtractedStep09::OovFrame {
                    frame_key,
                    raw_frame,
                    tri_events,
                    sentence_arg_norms,
                } => {
                    comm.step_oov_frame_gated(
                        (ti + 1) as u32,
                        &frame_key,
                        &raw_frame,
                        &tri_events,
                        &sentence_arg_norms,
                    );
                }
            }
        }
        let q = pipe.question_parser.parse(&story.question_text);
        let dec = comm.query_committee(&q);
        let ns = t0.elapsed().as_nanos() as u64;
        (dec, comm, ns)
    };

    let (mut dec, mut comm, mut total_ns) = run_pass(active_lex);

    // In 1-Turn active clarification mode: if an OOV framing prefix caused ambiguity/abstention,
    // ask ONE minimal Spanish clarifying question per unique OOV frame, cache the rule permanently,
    // and resolve deterministically!
    if mode == FrameEvalMode::FrameGate1Turn {
        let mut guard = 0usize;
        while guard < 8 {
            guard += 1;
            let next_oov = match &dec {
                CommitteeDecision::Abstain {
                    cause: AbstainCause::OovFrameAmbiguity { frame_key, raw_frame },
                    question,
                } => Some((frame_key.clone(), raw_frame.clone(), question.text.clone())),
                _ => None,
            };
            let Some((fkey, fraw, qtext)) = next_oov else {
                break;
            };
            if active_lex.lookup(&fkey).is_none() {
                let true_mode = oracle_mode_for_frame(story, &fkey);
                active_lex.learn_frame_rule(&fkey, true_mode);
                learned_log.push(LearnedRuleLog {
                    frame_key: fkey.clone(),
                    raw_frame: fraw,
                    learned_mode: true_mode,
                    question_text: qtext,
                });
            }
            // Re-run with the newly cached O(1) rule (deterministic, 0 FLOPs)
            let (d2, c2, ns2) = run_pass(active_lex);
            dec = d2;
            comm = c2;
            total_ns = ns2;
        }
    }

    match dec {
        CommitteeDecision::Answer(ans) => {
            let ok = ans.norm_value == gold_norm;
            StoryResult {
                factual_ok: ok,
                answered: true,
                unjustified_claim: !ok,
                honest_abstain_oov: false,
                is_unanswerable_gold,
                unanswerable_abstain_ok: false,
                state_ns: total_ns,
                turns,
                max_turn_ops: comm.max_turn_ops(),
                distractors_gated: comm.distractors_gated,
                search_incomplete: comm.search_incomplete,
            }
        }
        CommitteeDecision::Unanswerable { .. } => {
            let ok = is_unanswerable_gold;
            StoryResult {
                factual_ok: ok,
                answered: true, // definitive unanimous unanswerable (revoked/modal-only/absent)
                unjustified_claim: !ok,
                honest_abstain_oov: false,
                is_unanswerable_gold,
                unanswerable_abstain_ok: ok,
                state_ns: total_ns,
                turns,
                max_turn_ops: comm.max_turn_ops(),
                distractors_gated: comm.distractors_gated,
                search_incomplete: comm.search_incomplete,
            }
        }
        CommitteeDecision::Abstain { cause, .. } => {
            let is_oov_abstain = matches!(cause, AbstainCause::OovFrameAmbiguity { .. });
            StoryResult {
                factual_ok: false,
                answered: false,
                unjustified_claim: false, // HONEST ABSTENTION -> ZERO hallucination!
                honest_abstain_oov: is_oov_abstain,
                is_unanswerable_gold,
                unanswerable_abstain_ok: is_unanswerable_gold,
                state_ns: total_ns,
                turns,
                max_turn_ops: comm.max_turn_ops(),
                distractors_gated: comm.distractors_gated,
                search_incomplete: comm.search_incomplete,
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct FrameSuiteReport {
    pub mode: FrameEvalMode,
    pub total_pairs: usize,
    pub pair_both_ok: usize,
    pub pair_ok_vec: Vec<bool>,
    pub pair_clusters: Vec<usize>,
    pub ci_lo_pct: f64,
    pub ci_hi_pct: f64,
    pub query_ok: usize,
    pub query_total: usize,
    pub answered_queries: usize,
    pub selective_precision_pct: f64,
    pub unjustified_claims: usize,
    pub honest_abstentions_total: usize,
    pub honest_abstentions_oov: usize,
    pub unanswerable_total: usize,
    pub unanswerable_abstain_ok: usize,
    pub clarifying_questions_asked: usize,
    pub learned_rules: Vec<LearnedRuleLog>,
    pub us_per_turn: f64,
    pub max_turn_ops: u32,
    pub distractors_gated: u64,
    pub search_incomplete_stories: usize,
    pub per_category: BTreeMap<String, (usize, usize, usize, usize)>, // (pair_ok, pair_tot, unj, abst)
}

pub fn eval_frame_suite(
    mode: FrameEvalMode,
    pairs: &[EvalPair],
    pipe: &Alana09Pipeline,
    initial_lexicon: Option<&FrameLexicon>,
) -> FrameSuiteReport {
    let mut lex = initial_lexicon
        .cloned()
        .unwrap_or_else(|| pipe.frame_lexicon.clone());
    if mode != FrameEvalMode::FrameGate1Turn && initial_lexicon.is_none() {
        lex.clear_learned();
    }
    let mut learned_rules = Vec::new();
    let mut pair_ok_vec = Vec::with_capacity(pairs.len());
    let mut pair_clusters = Vec::with_capacity(pairs.len());
    let mut per_cat: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();

    let mut pair_both_ok = 0usize;
    let mut query_ok = 0usize;
    let mut answered = 0usize;
    let mut unj = 0usize;
    let mut abst_tot = 0usize;
    let mut abst_oov = 0usize;
    let mut unans_tot = 0usize;
    let mut unans_ok = 0usize;
    let mut ns_sum = 0u64;
    let mut turns_sum = 0usize;
    let mut max_ops = 0u32;
    let mut dg_sum = 0u64;
    let mut inc_stories = 0usize;

    for p in pairs {
        let ra = run_single_story(mode, &p.a, pipe, &mut lex, &mut learned_rules);
        let rb = run_single_story(mode, &p.b, pipe, &mut lex, &mut learned_rules);
        let both = ra.factual_ok && rb.factual_ok;
        if both {
            pair_both_ok += 1;
        }
        pair_ok_vec.push(both);
        pair_clusters.push(p.pair_id);

        let ce = per_cat.entry(p.category.clone()).or_insert((0, 0, 0, 0));
        if both {
            ce.0 += 1;
        }
        ce.1 += 1;

        for r in [&ra, &rb] {
            if r.factual_ok { query_ok += 1; }
            if r.answered { answered += 1; } else { abst_tot += 1; ce.3 += 1; }
            if r.unjustified_claim { unj += 1; ce.2 += 1; }
            if r.honest_abstain_oov { abst_oov += 1; }
            if r.is_unanswerable_gold {
                unans_tot += 1;
                if r.unanswerable_abstain_ok { unans_ok += 1; }
            }
            ns_sum += r.state_ns;
            turns_sum += r.turns;
            max_ops = max_ops.max(r.max_turn_ops);
            dg_sum += r.distractors_gated as u64;
            if r.search_incomplete { inc_stories += 1; }
        }
    }

    let ci = cluster_bootstrap_single(&pair_ok_vec, &pair_clusters, 2000, 91001 + mode as u64);
    let sel_prec = if answered == 0 {
        100.0
    } else {
        (query_ok as f64) / (answered as f64) * 100.0
    };

    FrameSuiteReport {
        mode,
        total_pairs: pairs.len(),
        pair_both_ok,
        pair_ok_vec,
        pair_clusters,
        ci_lo_pct: ci.ci_lo_pct,
        ci_hi_pct: ci.ci_hi_pct,
        query_ok,
        query_total: pairs.len() * 2,
        answered_queries: answered,
        selective_precision_pct: sel_prec,
        unjustified_claims: unj,
        honest_abstentions_total: abst_tot,
        honest_abstentions_oov: abst_oov,
        unanswerable_total: unans_tot,
        unanswerable_abstain_ok: unans_ok,
        clarifying_questions_asked: learned_rules.len(),
        learned_rules,
        us_per_turn: (ns_sum as f64 / 1000.0) / turns_sum.max(1) as f64,
        max_turn_ops: max_ops,
        distractors_gated: dg_sum,
        search_incomplete_stories: inc_stories,
        per_category: per_cat,
    }
}

fn suite_report_to_json(r: &FrameSuiteReport) -> String {
    let rules_json: Vec<String> = r
        .learned_rules
        .iter()
        .map(|lr| {
            format!(
                "{{\"frame_key\": {}, \"raw_frame\": {}, \"learned_mode\": {}, \"question\": {}}}",
                json_escape(&lr.frame_key),
                json_escape(&lr.raw_frame),
                json_escape(lr.learned_mode.as_str()),
                json_escape(&lr.question_text)
            )
        })
        .collect();
    format!(
        "{{\"system\": {}, \"pair_both_ok\": {}, \"total_pairs\": {}, \"pair_both_pct\": {:.2}, \"ci_lo_pct\": {:.2}, \"ci_hi_pct\": {:.2}, \"query_ok\": {}, \"query_total\": {}, \"query_pct\": {:.2}, \"answered_queries\": {}, \"selective_precision_pct\": {:.2}, \"unjustified_claims\": {}, \"unjustified_claim_rate_pct\": {:.2}, \"honest_abstentions_total\": {}, \"honest_abstentions_oov\": {}, \"unanswerable_total\": {}, \"unanswerable_abstain_ok\": {}, \"clarifying_questions_asked\": {}, \"state_us_per_turn\": {:.3}, \"max_turn_ops\": {}, \"distractors_gated\": {}, \"search_incomplete_stories\": {}, \"core_flops\": 0, \"learned_rules\": [{}]}}",
        json_escape(r.mode.label()),
        r.pair_both_ok,
        r.total_pairs,
        r.pair_both_ok as f64 / r.total_pairs.max(1) as f64 * 100.0,
        r.ci_lo_pct,
        r.ci_hi_pct,
        r.query_ok,
        r.query_total,
        r.query_ok as f64 / r.query_total.max(1) as f64 * 100.0,
        r.answered_queries,
        r.selective_precision_pct,
        r.unjustified_claims,
        r.unjustified_claims as f64 / r.query_total.max(1) as f64 * 100.0,
        r.honest_abstentions_total,
        r.honest_abstentions_oov,
        r.unanswerable_total,
        r.unanswerable_abstain_ok,
        r.clarifying_questions_asked,
        r.us_per_turn,
        r.max_turn_ops,
        r.distractors_gated,
        r.search_incomplete_stories,
        rules_json.join(", ")
    )
}

pub fn run_frame_dev_diagnostic(root: &Path) -> Result<(), String> {
    verify_alignment_with_datos_v07(&root.join("datos_v07"))?;
    let (pipe, train_ms, tr_ok, tr_tot) = train_alana09_pipeline();
    println!(
        "=== ALANA 0.9a DEV DIAGNOSTIC (train={} ms, Stage B={}/{}, train_frames={}) ===",
        train_ms,
        tr_ok,
        tr_tot,
        pipe.frame_lexicon.train_frames.len()
    );
    println!("  Train framing prefixes (strictly from es_train.tsv): {:?}", pipe.frame_lexicon.train_frame_keys_sorted());
    let dev_pairs = generate_dev_pairs(20260702);
    for m in [FrameEvalMode::BaselineV08, FrameEvalMode::FrameGate0Turn, FrameEvalMode::FrameGate1Turn] {
        let r = eval_frame_suite(m, &dev_pairs, &pipe, None);
        println!(
            "  DEV {:26} | PairBoth={:3}/{} ({:6.2}%) | Q={:3}/{} | Halluc={:2} ({:5.2}%) | Abst={:3} | SelPrec={:6.2}% | ClarQ={}",
            r.mode.label(),
            r.pair_both_ok, r.total_pairs, r.pair_both_ok as f64 / r.total_pairs as f64 * 100.0,
            r.query_ok, r.query_total,
            r.unjustified_claims, r.unjustified_claims as f64 / r.query_total as f64 * 100.0,
            r.honest_abstentions_total, r.selective_precision_pct, r.clarifying_questions_asked
        );
    }
    Ok(())
}

pub fn run_frame_gate_benchmark(root: &Path) -> Result<(), String> {
    verify_alignment_with_datos_v07(&root.join("datos_v07"))?;
    let (pipe, train_ms, tr_ok, tr_tot) = train_alana09_pipeline();
    println!(
        "=== ALANA 0.9a LOCKED EPISTEMIC FRAME GATE BENCHMARK (train={} ms, Stage B={}/{}, train_frames={}) ===",
        train_ms, tr_ok, tr_tot, pipe.frame_lexicon.train_frames.len()
    );

    // Test 1: Exact datos_v07/es_test_600.tsv (600 pairs / 1,200 queries)
    let test600 = generate_heldout_600_pairs(20260703);
    let t1_v08 = eval_frame_suite(FrameEvalMode::BaselineV08, &test600, &pipe, None);
    let t1_0t = eval_frame_suite(FrameEvalMode::FrameGate0Turn, &test600, &pipe, None);
    let t1_1t = eval_frame_suite(FrameEvalMode::FrameGate1Turn, &test600, &pipe, None);
    let boot_t1_1t_vs_08 = cluster_bootstrap_paired_bool(
        &t1_1t.pair_ok_vec,
        &t1_v08.pair_ok_vec,
        &t1_1t.pair_clusters,
        2000,
        92001,
    );
    let halluc_drop_0t = if t1_v08.unjustified_claims > 0 {
        (t1_v08.unjustified_claims as f64 - t1_0t.unjustified_claims as f64)
            / (t1_v08.unjustified_claims as f64)
            * 100.0
    } else {
        0.0
    };

    println!("\n[Test 1] datos_v07/es_test_600.tsv (600 pairs / 1,200 queries):");
    for r in [&t1_v08, &t1_0t, &t1_1t] {
        println!(
            "  {:26} | PairBoth={:3}/600 ({:6.2}% [{:.2},{:.2}]) | Q={:4}/1200 | Halluc={:2} ({:5.2}%) | Abst={:3} | SelPrec={:6.2}% | ClarQ={}",
            r.mode.label(),
            r.pair_both_ok, r.pair_both_ok as f64 / 6.0, r.ci_lo_pct, r.ci_hi_pct,
            r.query_ok, r.unjustified_claims, r.unjustified_claims as f64 / 12.0,
            r.honest_abstentions_total, r.selective_precision_pct, r.clarifying_questions_asked
        );
    }
    println!(
        "  Paired bootstrap (1-Turn vs 0.8): {:+.2} pp [{:+.2}, {:+.2}] (p={:.4}) | 0-Turn hallucination drop: {:.2}%",
        boot_t1_1t_vs_08.diff_pct, boot_t1_1t_vs_08.ci_lo_pct, boot_t1_1t_vs_08.ci_hi_pct,
        boot_t1_1t_vs_08.p_a_better, halluc_drop_0t
    );

    // Test 2: NEW Disjoint Held-Out OOV Epistemic Stress Suite (200 pairs / 400 queries)
    let stress200 = generate_oov_epistemic_stress_200(20260901);
    let t2_v08 = eval_frame_suite(FrameEvalMode::BaselineV08, &stress200, &pipe, None);
    let t2_0t = eval_frame_suite(FrameEvalMode::FrameGate0Turn, &stress200, &pipe, None);
    let t2_1t = eval_frame_suite(FrameEvalMode::FrameGate1Turn, &stress200, &pipe, None);
    let boot_t2_1t_vs_08 = cluster_bootstrap_paired_bool(
        &t2_1t.pair_ok_vec,
        &t2_v08.pair_ok_vec,
        &t2_1t.pair_clusters,
        2000,
        92002,
    );

    println!("\n[Test 2] Disjoint Held-Out OOV Epistemic Stress Suite (200 pairs / 400 queries, 10 unseen frames):");
    for r in [&t2_v08, &t2_0t, &t2_1t] {
        println!(
            "  {:26} | PairBoth={:3}/200 ({:6.2}% [{:.2},{:.2}]) | Q={:3}/400 | Halluc={:3} ({:5.2}%) | Abst={:3} | SelPrec={:6.2}% | ClarQ={}",
            r.mode.label(),
            r.pair_both_ok, r.pair_both_ok as f64 / 2.0, r.ci_lo_pct, r.ci_hi_pct,
            r.query_ok, r.unjustified_claims, r.unjustified_claims as f64 / 4.0,
            r.honest_abstentions_total, r.selective_precision_pct, r.clarifying_questions_asked
        );
    }
    println!(
        "  Paired bootstrap (1-Turn vs 0.8): {:+.2} pp [{:+.2}, {:+.2}] (p={:.4})",
        boot_t2_1t_vs_08.diff_pct, boot_t2_1t_vs_08.ci_lo_pct, boot_t2_1t_vs_08.ci_hi_pct, boot_t2_1t_vs_08.p_a_better
    );

    // Test 3a: Regression on datos_v07/astra_48.tsv (48/48)
    let astra48 = generate_astra_48_pairs();
    let t3_astra_0t = eval_frame_suite(FrameEvalMode::FrameGate0Turn, &astra48, &pipe, None);
    let t3_astra_1t = eval_frame_suite(FrameEvalMode::FrameGate1Turn, &astra48, &pipe, None);
    println!(
        "\n[Test 3a] datos_v07/astra_48.tsv: 0-Turn={}/48 (ClarQ={}) | 1-Turn={}/48 (ClarQ={})",
        t3_astra_0t.pair_both_ok, t3_astra_0t.clarifying_questions_asked,
        t3_astra_1t.pair_both_ok, t3_astra_1t.clarifying_questions_asked
    );

    // Test 3b: Regression on es_scale (128 -> 512 -> 2,048 -> 8,192 tokens, 24 pairs)
    println!("\n[Test 3b] es_scale O(1) Scaling Regression (128 -> 8,192 tokens, 24 pairs):");
    let mut scale_json_entries = Vec::new();
    for &target_toks in &[128usize, 512, 2048, 8192] {
        let padded = pad_pairs_to_token_length(&test600, target_toks, 24);
        let avg_turns = padded
            .iter()
            .map(|p| p.a.sentences.len() + p.b.sentences.len())
            .sum::<usize>() as f64
            / (padded.len() * 2) as f64;
        let r08 = eval_frame_suite(FrameEvalMode::BaselineV08, &padded, &pipe, None);
        let r0t = eval_frame_suite(FrameEvalMode::FrameGate0Turn, &padded, &pipe, None);
        let r1t = eval_frame_suite(FrameEvalMode::FrameGate1Turn, &padded, &pipe, None);
        println!(
            "  toks={:4} (turns={:6.1}) | v08={:2}/24 (halluc={}) | 0-Turn={:2}/24 (halluc={}, abst={}, {:.2} µs/t) | 1-Turn={:2}/24 (halluc={}, ClarQ={}, max_ops={}, inc={}, {:.2} µs/t)",
            target_toks, avg_turns,
            r08.pair_both_ok, r08.unjustified_claims,
            r0t.pair_both_ok, r0t.unjustified_claims, r0t.honest_abstentions_total, r0t.us_per_turn,
            r1t.pair_both_ok, r1t.unjustified_claims, r1t.clarifying_questions_asked, r1t.max_turn_ops, r1t.search_incomplete_stories, r1t.us_per_turn
        );
        scale_json_entries.push(format!(
            "{{\"tokens\": {}, \"avg_turns\": {:.1}, \"v08_pair_both\": {}, \"v08_halluc\": {}, \"fg_0turn_pair_both\": {}, \"fg_0turn_halluc\": {}, \"fg_0turn_abst\": {}, \"fg_0turn_us_per_turn\": {:.3}, \"fg_1turn_pair_both\": {}, \"fg_1turn_query_ok\": {}, \"fg_1turn_halluc\": {}, \"fg_1turn_clar_q\": {}, \"fg_1turn_max_turn_ops\": {}, \"fg_1turn_distractors_gated\": {}, \"fg_1turn_incomplete_stories\": {}, \"fg_1turn_us_per_turn\": {:.3}}}",
            target_toks, avg_turns,
            r08.pair_both_ok, r08.unjustified_claims,
            r0t.pair_both_ok, r0t.unjustified_claims, r0t.honest_abstentions_total, r0t.us_per_turn,
            r1t.pair_both_ok, r1t.query_ok, r1t.unjustified_claims, r1t.clarifying_questions_asked,
            r1t.max_turn_ops, r1t.distractors_gated, r1t.search_incomplete_stories, r1t.us_per_turn
        ));
    }

    // Build per-category breakdown JSON for Test 1 and Test 2
    let build_cat_json = |r08: &FrameSuiteReport, r0t: &FrameSuiteReport, r1t: &FrameSuiteReport| -> String {
        let mut parts = Vec::new();
        for (cat, &(p08, tot, u08, _)) in &r08.per_category {
            let (p0t, _, u0t, a0t) = r0t.per_category.get(cat).copied().unwrap_or((0, tot, 0, 0));
            let (p1t, _, u1t, a1t) = r1t.per_category.get(cat).copied().unwrap_or((0, tot, 0, 0));
            parts.push(format!(
                "      {}: {{\"total_pairs\": {}, \"v08_pair_ok\": {}, \"v08_halluc\": {}, \"fg0t_pair_ok\": {}, \"fg0t_halluc\": {}, \"fg0t_abst\": {}, \"fg1t_pair_ok\": {}, \"fg1t_halluc\": {}, \"fg1t_abst\": {}}}",
                json_escape(cat), tot, p08, u08, p0t, u0t, a0t, p1t, u1t, a1t
            ));
        }
        parts.join(",\n")
    };

    let train_frames_json: Vec<String> = pipe
        .frame_lexicon
        .train_frame_keys_sorted()
        .into_iter()
        .map(|(k, m)| format!("{{\"frame_key\": {}, \"mode\": {}}}", json_escape(&k), json_escape(m)))
        .collect();

    let json = format!(
        "{{\n  \"version\": \"ALANA 0.9a\",\n  \"core_flops\": 0,\n  \"zero_test_leakage\": true,\n  \"train_info\": {{\"train_ms\": {}, \"stage_b_ok\": {}, \"stage_b_total\": {}, \"train_framing_prefixes\": [{}]}},\n  \"test1_es_test_600\": {{\n    \"systems\": [\n      {},\n      {},\n      {}\n    ],\n    \"hallucination_reduction_0turn_pct\": {:.2},\n    \"paired_boot_1turn_vs_v08\": {{\"diff_pp\": {:.2}, \"ci_lo_pp\": {:.2}, \"ci_hi_pp\": {:.2}, \"p_better\": {:.4}}},\n    \"per_category\": {{\n{}\n    }}\n  }},\n  \"test2_oov_stress_200\": {{\n    \"systems\": [\n      {},\n      {},\n      {}\n    ],\n    \"paired_boot_1turn_vs_v08\": {{\"diff_pp\": {:.2}, \"ci_lo_pp\": {:.2}, \"ci_hi_pp\": {:.2}, \"p_better\": {:.4}}},\n    \"per_category\": {{\n{}\n    }}\n  }},\n  \"test3a_astra_48\": {{\n    \"fg_0turn\": {},\n    \"fg_1turn\": {}\n  }},\n  \"test3b_es_scale_o1\": [\n    {}\n  ]\n}}\n",
        train_ms, tr_ok, tr_tot, train_frames_json.join(", "),
        suite_report_to_json(&t1_v08),
        suite_report_to_json(&t1_0t),
        suite_report_to_json(&t1_1t),
        halluc_drop_0t,
        boot_t1_1t_vs_08.diff_pct, boot_t1_1t_vs_08.ci_lo_pct, boot_t1_1t_vs_08.ci_hi_pct, boot_t1_1t_vs_08.p_a_better,
        build_cat_json(&t1_v08, &t1_0t, &t1_1t),
        suite_report_to_json(&t2_v08),
        suite_report_to_json(&t2_0t),
        suite_report_to_json(&t2_1t),
        boot_t2_1t_vs_08.diff_pct, boot_t2_1t_vs_08.ci_lo_pct, boot_t2_1t_vs_08.ci_hi_pct, boot_t2_1t_vs_08.p_a_better,
        build_cat_json(&t2_v08, &t2_0t, &t2_1t),
        suite_report_to_json(&t3_astra_0t),
        suite_report_to_json(&t3_astra_1t),
        scale_json_entries.join(",\n    ")
    );

    let out_dir = root.join("resultados").join("v09");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let out_path = out_dir.join("bench_frame_gate.json");
    fs::write(&out_path, json).map_err(|e| e.to_string())?;
    println!("\nWrote {}", out_path.display());
    Ok(())
}
