//! Native 0-FLOPs Bridge to unmodified verified ALANA 0.10 Composable 6-Micro-Op World Algebra,
//! Non-Mutating Counterfactual Simulator, and Contradiction Guard.
//! Protocol (stdin -> stdout, 1 UTF-8 line per request):
//!   DUMP_SUITE4
//!   QUERY\t<sent1 || sent2 || ...>\t<question>
//!   PING
//!   QUIT
//! Zero external crates; imports read-only verified source modules from `alana10/src/`.

#![allow(dead_code)]

#[path = "../../../../alana10/src/algebra.rs"]
mod algebra;
#[path = "../../../../alana10/src/benchmark10.rs"]
mod benchmark10;
#[path = "../../../../alana10/src/circuits.rs"]
mod circuits;
#[path = "../../../../alana10/src/corpus10.rs"]
mod corpus10;
#[path = "../../../../alana10/src/extractor10.rs"]
mod extractor10;
#[path = "../../../../alana10/src/hash_sha.rs"]
mod hash_sha;
#[path = "../../../../alana10/src/simulator.rs"]
mod simulator;
#[path = "../../../../alana10/src/synthesizer.rs"]
mod synthesizer;

use std::io::{self, BufRead, Write};
use std::time::Instant;

use algebra::{
    CommitteeDecision10, ContradictionKind, ProgramCommittee, Query10, QueryVal, RelId,
    StepOutcome, WorldState10,
};
use benchmark10::train_alana10_pipeline;
use corpus10::{generate_suite1_pairs, generate_suite2_cases, Suite1Category, Suite2Kind};
use extractor10::ParsedQuery10;
use hash_sha::json_escape;
use simulator::{assert_world_unchanged, simulate_plan, SimStep};
use synthesizer::generate_committee_candidates;

fn json_opt_str(v: Option<&str>) -> String {
    match v {
        Some(s) => json_escape(s),
        None => "null".to_string(),
    }
}

fn json_opt_i64(v: Option<i64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_u32(v: Option<u32>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_bool(v: Option<bool>) -> String {
    match v {
        Some(b) => b.to_string(),
        None => "null".to_string(),
    }
}

fn json_str_list(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|s| json_escape(s)).collect();
    format!("[{}]", parts.join(", "))
}

fn json_u32_list(items: &[u32]) -> String {
    let parts: Vec<String> = items.iter().map(|n| n.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

/// Deterministic 40-case representative held-out Suite 4 directly from ALANA 0.10's locked Test A/B generators:
///   - 10 `comprar` stories (first 5 pairs of Comprar from generate_suite1_pairs(400, false, 20261010))
///   - 10 `intercambiar` stories (first 5 pairs of Intercambiar from generate_suite1_pairs(400, false, 20261010))
///   - 10 `whatif_2step` cases (first 10 WhatIf2Step cases from generate_suite2_cases(false, 20261020))
///   - 10 `contradiction` cases (first 3 InsufficientFunds + first 2 InsufficientStock +
///                               first 3 OwnershipMismatch + first 2 HolderMismatch from Suite 2)
fn dump_suite4_json() -> String {
    let s1 = generate_suite1_pairs(400, false, 20261010);
    let s2 = generate_suite2_cases(false, 20261020);

    let mut entries: Vec<String> = Vec::with_capacity(40);
    let mut seq_id = 0usize;

    // 1. First 10 `comprar` (5 pairs)
    for st in s1.iter().filter(|x| x.category == Suite1Category::Comprar).take(10) {
        let gold_str = st.gold.display();
        let is_int = matches!(st.gold, QueryVal::Int(_));
        entries.push(format!(
            "{{\"id\": {}, \"subsuite\": \"comprar\", \"pair_id\": {}, \"side\": {}, \"sentences\": {}, \"question\": {}, \"gold_answer\": {}, \"gold_is_int\": {}, \"gold_bool\": null, \"gold_signed_margin\": null, \"gold_contradiction_kind\": null}}",
            seq_id,
            st.pair_id,
            json_escape(&st.side.to_string()),
            json_str_list(&st.sentences),
            json_escape(&st.question_text),
            json_escape(&gold_str),
            is_int
        ));
        seq_id += 1;
    }

    // 2. First 10 `intercambiar` (5 pairs)
    for st in s1.iter().filter(|x| x.category == Suite1Category::Intercambiar).take(10) {
        let gold_str = st.gold.display();
        entries.push(format!(
            "{{\"id\": {}, \"subsuite\": \"intercambiar\", \"pair_id\": {}, \"side\": {}, \"sentences\": {}, \"question\": {}, \"gold_answer\": {}, \"gold_is_int\": false, \"gold_bool\": null, \"gold_signed_margin\": null, \"gold_contradiction_kind\": null}}",
            seq_id,
            st.pair_id,
            json_escape(&st.side.to_string()),
            json_str_list(&st.sentences),
            json_escape(&st.question_text),
            json_escape(&gold_str)
        ));
        seq_id += 1;
    }

    // 3. First 10 `whatif_2step`
    for c in s2.iter().filter(|x| x.kind == Suite2Kind::WhatIf2Step).take(10) {
        let gold_str = if c.gold_bool { "Sí" } else { "No" };
        entries.push(format!(
            "{{\"id\": {}, \"subsuite\": \"whatif_2step\", \"pair_id\": {}, \"side\": \"W\", \"sentences\": {}, \"question\": {}, \"gold_answer\": {}, \"gold_is_int\": false, \"gold_bool\": {}, \"gold_signed_margin\": {}, \"gold_contradiction_kind\": null}}",
            seq_id,
            c.case_id,
            json_str_list(&c.sentences),
            json_escape(&c.question_text),
            json_escape(gold_str),
            c.gold_bool,
            json_opt_i64(c.gold_signed_margin)
        ));
        seq_id += 1;
    }

    // 4. Stratified 10 `contradiction` (3 InsufficientFunds, 2 InsufficientStock, 3 OwnershipMismatch, 2 HolderMismatch)
    let quotas = [
        (ContradictionKind::InsufficientFunds, 3usize),
        (ContradictionKind::InsufficientStock, 2usize),
        (ContradictionKind::OwnershipMismatch, 3usize),
        (ContradictionKind::HolderMismatch, 2usize),
    ];
    for (kind, take_n) in quotas {
        for c in s2
            .iter()
            .filter(|x| x.kind == Suite2Kind::ContradictionTrue && x.gold_contradiction_kind == Some(kind))
            .take(take_n)
        {
            entries.push(format!(
                "{{\"id\": {}, \"subsuite\": \"contradiction\", \"pair_id\": {}, \"side\": \"C\", \"sentences\": {}, \"question\": {}, \"gold_answer\": {}, \"gold_is_int\": false, \"gold_bool\": true, \"gold_signed_margin\": null, \"gold_contradiction_kind\": {}}}",
                seq_id,
                c.case_id,
                json_str_list(&c.sentences),
                json_escape(&c.question_text),
                json_escape(kind.as_str()),
                json_escape(kind.as_str())
            ));
            seq_id += 1;
        }
    }

    format!("{{\"suite4_cases\": [{}]}}", entries.join(", "))
}

fn format_direct_fallback(q: &Query10, val: &QueryVal, turn_id: u32) -> (String, String) {
    let cite = if turn_id > 0 {
        format!("[fuente: turno #{}]", turn_id)
    } else {
        "[fuente: estado actual]".to_string()
    };
    let text = match (q, val) {
        (Query10::Rel { entity, rel, .. }, QueryVal::Entity(v)) => match rel {
            RelId::Owner => format!("Actualmente, el propietario de {} es {} {}.", entity, v, cite),
            RelId::Holder => format!("Actualmente, {} está en poder de {} {}.", entity, v, cite),
            RelId::Lender => format!("Quien prestó {} es {} {}.", entity, v, cite),
            RelId::Location => format!("Actualmente, {} se encuentra en {} {}.", entity, v, cite),
        },
        (Query10::IntAttr { entity, attr }, QueryVal::Int(n)) => {
            let unit = if *n == 1 || *n == -1 {
                attr.unit_singular()
            } else {
                attr.unit_plural()
            };
            format!("Actualmente, {} dispone de {} {} {}.", entity, n, unit, cite)
        }
        (Query10::HasContradiction, QueryVal::Bool(false)) => {
            format!("No se detectó ninguna contradicción en la última operación {}.", cite)
        }
        _ => format!("Resultado verificado: {} {}.", val.display(), cite),
    };
    (cite, text)
}

fn main() {
    let t0 = Instant::now();
    let pipe = train_alana10_pipeline();
    let startup_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let _ = writeln!(
        out,
        "{{\"ready\": true, \"engine\": \"alana10\", \"startup_ms\": {:.2}, \"num_signatures\": {}, \"freetext_train_ok\": {}, \"freetext_train_total\": {}}}",
        startup_ms,
        pipe.freetext_synth.num_signatures,
        pipe.freetext_synth.train_correct,
        pipe.freetext_synth.train_total
    );
    let _ = out.flush();

    let lib = &pipe.freetext_synth.library;
    let stdin = io::stdin();
    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "QUIT" {
            break;
        }
        if trimmed == "PING" {
            let _ = writeln!(out, "{{\"ok\": true, \"engine\": \"alana10\"}}");
            let _ = out.flush();
            continue;
        }
        if trimmed == "DUMP_SUITE4" {
            let _ = writeln!(out, "{}", dump_suite4_json());
            let _ = out.flush();
            continue;
        }

        if let Some(rest) = trimmed.strip_prefix("QUERY\t") {
            let (hist_raw, question) = match rest.split_once('\t') {
                Some((h, q)) => (h, q.trim()),
                None => ("", rest.trim()),
            };
            let sentences: Vec<String> = hist_raw
                .split(" || ")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
                .collect();

            let ts0 = Instant::now();
            let mut comm = ProgramCommittee::new();
            let mut last_direct_world = WorldState10::new();
            let mut last_outcome = StepOutcome::Committed;
            for (ti, sent) in sentences.iter().enumerate() {
                let (fr, content_norms) = pipe.role_tagger.extract_frame(sent, (ti + 1) as u32);
                if let Some(p) = lib.lookup_declarative(&fr) {
                    comm.step_known(p, &fr);
                    last_outcome = last_direct_world.execute_program(p, &fr);
                } else if fr.pred_verb != "<no_pred>" {
                    let cands = generate_committee_candidates(fr.arity());
                    comm.step_unseen_gated(&fr.verb_arity_sig(), &fr, &cands, &content_norms);
                }
            }
            let parsed_q = pipe.q_parser.parse(question, &pipe.role_tagger);
            let state_us = ts0.elapsed().as_nanos() as f64 / 1000.0;

            let mut sim_us = 0.0f64;
            let mut non_mutating = true;

            let (
                status,
                query_kind,
                answer,
                signed_margin,
                pre_value,
                feasible,
                contra_kind,
                turn_cite,
                source_turns,
                cite_tag,
                explanation,
                fallback_text,
            ) = match parsed_q {
                ParsedQuery10::Direct(Query10::HasContradiction) => {
                    let alert_opt = match &last_outcome {
                        StepOutcome::Rejected(a) => Some(a.clone()),
                        StepOutcome::Committed => last_direct_world.contradictions.last().cloned(),
                    };
                    if let Some(alert) = alert_opt {
                        let ctag = format!("[fuente: turno #{}]", alert.turn);
                        let fb = if alert.message.contains("[fuente:") {
                            alert.message.clone()
                        } else {
                            format!("{} {}", alert.message, ctag)
                        };
                        (
                            "Contradiction",
                            "contradiction",
                            Some(alert.kind.as_str().to_string()),
                            None,
                            None,
                            Some(false),
                            Some(alert.kind.as_str().to_string()),
                            Some(alert.turn),
                            alert.source_turns,
                            Some(ctag),
                            alert.message,
                            fb,
                        )
                    } else {
                        let ctag = "[fuente: estado actual]".to_string();
                        let fb = format!("No se detectó ninguna contradicción en la última operación {}.", ctag);
                        (
                            "GroundedFact",
                            "contradiction",
                            Some("No".to_string()),
                            None,
                            None,
                            Some(true),
                            None,
                            None,
                            Vec::new(),
                            Some(ctag),
                            fb.clone(),
                            fb,
                        )
                    }
                }
                ParsedQuery10::Direct(q) => {
                    let qk = match q {
                        Query10::IntAttr { .. } => "direct_int",
                        _ => "direct_rel",
                    };
                    match comm.query(&q) {
                        CommitteeDecision10::Answer(a) => match &a.val {
                            QueryVal::None => (
                                "Abstain",
                                qk,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                Vec::new(),
                                None,
                                "No consta un valor verificado en el historial.".to_string(),
                                "No consta un valor verificado en el historial.".to_string(),
                            ),
                            _ => {
                                let (ctag, fb) = format_direct_fallback(&q, &a.val, a.turn_id);
                                let tc = if a.turn_id > 0 { Some(a.turn_id) } else { None };
                                let sturns = if a.turn_id > 0 { vec![a.turn_id] } else { Vec::new() };
                                (
                                    "GroundedFact",
                                    qk,
                                    Some(a.val.display()),
                                    None,
                                    None,
                                    None,
                                    None,
                                    tc,
                                    sturns,
                                    Some(ctag),
                                    fb.clone(),
                                    fb,
                                )
                            }
                        },
                        CommitteeDecision10::Clarify { question: cq, .. } => (
                            "Clarify",
                            qk,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Vec::new(),
                            None,
                            cq.clone(),
                            cq,
                        ),
                        CommitteeDecision10::AbstainIncomplete { reason } => (
                            "Abstain",
                            qk,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            Vec::new(),
                            None,
                            reason.clone(),
                            format!("No puedo afirmar un valor con certeza: {}.", reason),
                        ),
                    }
                }
                ParsedQuery10::Feasibility { action_frame, focus_actor } => {
                    let tsim = Instant::now();
                    let snap = last_direct_world.clone();
                    let steps: Vec<SimStep> = lib
                        .lookup_hypothetical(&action_frame)
                        .map(|p| vec![SimStep { prog: p, frame: action_frame }])
                        .unwrap_or_default();
                    let res = simulate_plan(&last_direct_world, &steps, focus_actor.as_deref(), None);
                    non_mutating = assert_world_unchanged(&snap, &last_direct_world);
                    sim_us = tsim.elapsed().as_nanos() as f64 / 1000.0;
                    let ctag = if res.source_turns.len() == 1 {
                        format!("[fuente: turno #{}]", res.source_turns[0])
                    } else if !res.source_turns.is_empty() {
                        let ps: Vec<String> = res.source_turns.iter().map(|t| format!("#{}", t)).collect();
                        format!("[fuente: turnos {}]", ps.join(", "))
                    } else {
                        "[fuente: estado actual]".to_string()
                    };
                    let ans_s = if res.feasible { "Sí" } else { "No" };
                    (
                        "GroundedFact",
                        "feasibility",
                        Some(ans_s.to_string()),
                        res.signed_margin,
                        res.pre_value,
                        Some(res.feasible),
                        res.failure.as_ref().map(|f| f.kind.as_str().to_string()),
                        res.source_turns.last().copied(),
                        res.source_turns,
                        Some(ctag),
                        res.explanation.clone(),
                        res.explanation,
                    )
                }
                ParsedQuery10::WhatIf { antecedents, consequent, focus_actor } => {
                    let tsim = Instant::now();
                    let snap = last_direct_world.clone();
                    let mut steps = Vec::new();
                    for af in antecedents {
                        if let Some(p) = lib.lookup_hypothetical(&af) {
                            steps.push(SimStep { prog: p, frame: af });
                        }
                    }
                    if let Some(p) = lib.lookup_hypothetical(&consequent) {
                        steps.push(SimStep { prog: p, frame: consequent });
                    }
                    let res = simulate_plan(&last_direct_world, &steps, focus_actor.as_deref(), None);
                    non_mutating = assert_world_unchanged(&snap, &last_direct_world);
                    sim_us = tsim.elapsed().as_nanos() as f64 / 1000.0;
                    let ctag = format!("[simulación {} pasos]", steps.len().max(2));
                    let ans_s = if res.feasible { "Sí" } else { "No" };
                    (
                        "GroundedFact",
                        "whatif_2step",
                        Some(ans_s.to_string()),
                        res.signed_margin,
                        res.pre_value,
                        Some(res.feasible),
                        res.failure.as_ref().map(|f| f.kind.as_str().to_string()),
                        res.source_turns.last().copied(),
                        res.source_turns,
                        Some(ctag),
                        res.explanation.clone(),
                        res.explanation,
                    )
                }
            };

            let json = format!(
                "{{\"engine\": \"alana10\", \"status\": {}, \"query_kind\": {}, \"answer\": {}, \"signed_margin\": {}, \"pre_value\": {}, \"feasible\": {}, \"contradiction_kind\": {}, \"turn_cite\": {}, \"source_turns\": {}, \"cite_tag\": {}, \"explanation\": {}, \"fallback_text\": {}, \"state_us\": {:.3}, \"sim_us\": {:.3}, \"total_turns\": {}, \"max_turn_ops\": {}, \"non_mutating\": {}, \"core_flops\": 0}}",
                json_escape(status),
                json_escape(query_kind),
                json_opt_str(answer.as_deref()),
                json_opt_i64(signed_margin),
                json_opt_i64(pre_value),
                json_opt_bool(feasible),
                json_opt_str(contra_kind.as_deref()),
                json_opt_u32(turn_cite),
                json_u32_list(&source_turns),
                json_opt_str(cite_tag.as_deref()),
                json_escape(&explanation),
                json_escape(&fallback_text),
                state_us,
                sim_us,
                sentences.len(),
                comm.max_turn_ops().max(last_direct_world.metrics.max_ops_single_turn),
                non_mutating,
            );
            let _ = writeln!(out, "{}", json);
            let _ = out.flush();
        } else {
            let _ = writeln!(out, "{{\"error\": \"unknown command\"}}");
            let _ = out.flush();
        }
    }
}
