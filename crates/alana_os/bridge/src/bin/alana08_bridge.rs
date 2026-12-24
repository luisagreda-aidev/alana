//! Native 0-FLOPs Bridge to unmodified verified ALANA 0.8 World-State & Coupled Copy-Gate Engine.
//! Protocol (stdin -> stdout, 1 UTF-8 line per request):
//!   QUERY\t<sent1 || sent2 || ...>\t<question>
//!   PING
//!   QUIT
//! Zero external crates; imports read-only verified source modules from `alana08/src/`.

#![allow(dead_code)]

#[path = "../../../../alana08/src/circuits.rs"]
mod circuits;
#[path = "../../../../alana08/src/compact_table.rs"]
mod compact_table;
#[path = "../../../../alana08/src/corpus08.rs"]
mod corpus08;
#[path = "../../../../alana08/src/coupled_gen.rs"]
mod coupled_gen;
#[path = "../../../../alana08/src/extractor08.rs"]
mod extractor08;
#[path = "../../../../alana08/src/hash_sha.rs"]
mod hash_sha;
#[path = "../../../../alana08/src/lm_reader.rs"]
mod lm_reader;
#[path = "../../../../alana08/src/state08.rs"]
mod state08;

use std::env;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use corpus08::generate_train_bundle;
use coupled_gen::realize_coupled_response;
use extractor08::{
    induce_spanish_predicates_indexed, Alana08Pipeline, ExtractedStep, QuestionParser08,
    RoleTagger08,
};
use hash_sha::json_escape;
use lm_reader::FrozenLm06;
use state08::{AbstainCause, CommitteeDecision, CommitteeState08, QueryKind};

fn json_opt_str(v: Option<&str>) -> String {
    match v {
        Some(s) => json_escape(s),
        None => "null".to_string(),
    }
}

fn json_opt_u32(v: Option<u32>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let root = if args.len() >= 2 {
        PathBuf::from(&args[1])
    } else {
        PathBuf::from(r"C:\Users\luisa\Documents\ALANA")
    };

    let t0 = Instant::now();
    let demo_path = root.join("demo").join("alana_es_demo.alana");
    let lm = FrozenLm06::load_file(&demo_path).unwrap_or_else(|e| {
        eprintln!("FATAL: failed loading frozen LM {}: {}", demo_path.display(), e);
        std::process::exit(1);
    });

    let train_bundle = generate_train_bundle(20260701);
    let role_tagger = RoleTagger08::train(&train_bundle.role_sentences, 28, 6, 42007);
    let question_parser = QuestionParser08::train(&train_bundle.questions, 20, 5, 52007);
    let ind_es = induce_spanish_predicates_indexed(&role_tagger, &train_bundle.induction_stories, 96);
    let pipe = Alana08Pipeline {
        role_tagger,
        question_parser,
        pred_ops: ind_es.pred_ops,
        verb_fallback_ops: ind_es.verb_fallback_ops,
        low_margin_threshold: 0,
    };
    let startup_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let _ = writeln!(
        out,
        "{{\"ready\": true, \"engine\": \"alana08\", \"startup_ms\": {:.2}, \"stage_b_ok\": {}, \"stage_b_total\": {}, \"lm_sha256\": {}}}",
        startup_ms, ind_es.train_correct, ind_es.train_total, json_escape(&lm.sha256)
    );
    let _ = out.flush();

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
            let _ = writeln!(out, "{{\"ok\": true, \"engine\": \"alana08\"}}");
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
            let mut comm = CommitteeState08::new();
            for (ti, sent) in sentences.iter().enumerate() {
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
            let parsed_query = pipe.question_parser.parse(question);
            let decision = comm.query_committee(&parsed_query);
            let state_us = ts0.elapsed().as_nanos() as f64 / 1000.0;

            let tg0 = Instant::now();
            let resp = realize_coupled_response(&lm, &sentences, question, &parsed_query, &decision);
            let fallback_gen_us = tg0.elapsed().as_nanos() as f64 / 1000.0;

            let (status, answer, turn_cite, cite_tag, has_tentative, tentative_val) = match &decision {
                CommitteeDecision::Answer(ans) => {
                    let ctag = format!("[fuente: turno #{}]", ans.turn_id);
                    (
                        "GroundedFact",
                        ans.value.clone(),
                        Some(ans.turn_id),
                        Some(ctag),
                        ans.has_tentative_flag,
                        ans.tentative_value.clone(),
                    )
                }
                CommitteeDecision::Unanswerable {
                    cause: AbstainCause::Revoked { turn_id },
                    ..
                } => (
                    "Revoked",
                    None,
                    Some(*turn_id),
                    Some(format!("[fuente: turno #{}]", turn_id)),
                    false,
                    None,
                ),
                CommitteeDecision::Unanswerable {
                    cause: AbstainCause::ModalOnly { turn_id, tentative_value },
                    ..
                } => (
                    "Abstain",
                    None,
                    Some(*turn_id),
                    Some(format!("[fuente: turno #{}]", turn_id)),
                    true,
                    Some(tentative_value.clone()),
                ),
                CommitteeDecision::Unanswerable { .. } => ("Abstain", None, None, None, false, None),
                CommitteeDecision::Abstain {
                    cause: AbstainCause::HypothesisDisagreement,
                    ..
                } => ("Clarify", None, None, None, false, None),
                CommitteeDecision::Abstain { .. } => ("Abstain", None, None, None, false, None),
            };

            let qkind_str = match &parsed_query.kind {
                QueryKind::Now => "now",
                QueryKind::First => "first",
                QueryKind::Before(_) => "before",
            };

            let json = format!(
                "{{\"engine\": \"alana08\", \"status\": {}, \"answer\": {}, \"turn_cite\": {}, \"cite_tag\": {}, \"epistemic_cause\": {}, \"fallback_text\": {}, \"entity\": {}, \"rel_type\": {}, \"query_kind\": {}, \"has_tentative_flag\": {}, \"tentative_value\": {}, \"copy_gate_verified\": {}, \"state_us\": {:.3}, \"fallback_gen_us\": {:.3}, \"total_turns\": {}, \"max_turn_ops\": {}, \"distractors_gated\": {}, \"core_flops\": 0}}",
                json_escape(status),
                json_opt_str(answer.as_deref()),
                json_opt_u32(turn_cite),
                json_opt_str(cite_tag.as_deref()),
                json_escape(&resp.epistemic_cause),
                json_escape(&resp.text),
                json_escape(&parsed_query.entity),
                json_escape(parsed_query.rel_type.as_str()),
                json_escape(qkind_str),
                has_tentative,
                json_opt_str(tentative_val.as_deref()),
                resp.copy_gate_verified,
                state_us,
                fallback_gen_us,
                sentences.len(),
                comm.max_turn_ops(),
                comm.distractors_gated,
            );
            let _ = writeln!(out, "{}", json);
            let _ = out.flush();
        } else {
            let _ = writeln!(out, "{{\"error\": \"unknown command\"}}");
            let _ = out.flush();
        }
    }
}
