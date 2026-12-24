//! Module 3 — Strict Anti-Leakage Benchmark Suite, 6-Way Factorial Comparison,
//! 2,000 Story-Clustered Bootstraps (95% CIs), O(1) Latency Scaling (128 -> 8,192 tokens),
//! Active Doubt Unseen-Predicate Recovery, and Pre-Evaluation SHA-256 Lock Verification.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::babi::{
    eval_babi_episodes, induce_babi_rules_indexed, load_babi_file, run_babi_active_doubt_one,
    BabiEpisode, BabiMode,
};
use crate::baselines::{predict_lexical_search, predict_recency_entity};
use crate::circuits::{cluster_bootstrap_single, paired_cluster_bootstrap_acc};
use crate::corpus_gen::{
    generate_astra_48_pairs, generate_dev_pairs, generate_heldout_600_pairs,
    generate_spanish_active_doubt_suite, generate_train_bundle, pad_pairs_to_token_length,
    verify_disjoint_pools, EvalPair, EvalStory,
};
use crate::extractor::{
    induce_spanish_predicates_indexed, Alana07Pipeline, ExtractedStep, QuestionParser07,
    RoleTagger07,
};
use crate::hash_sha::sha256_file;
use crate::state::{
    norm_key, AbstainReason, CommitteeDecision, CommitteeState, WorldOp, WorldState,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemKind {
    RecencyEntity,
    LexicalSearch,
    OracleEvents,
    FreeText,
    NoCommittee,
}

impl SystemKind {
    pub fn label(&self) -> &'static str {
        match self {
            SystemKind::RecencyEntity => "Recency-Entity",
            SystemKind::LexicalSearch => "Lexical-Search",
            SystemKind::OracleEvents => "ALANA-0.7-OracleEvents",
            SystemKind::FreeText => "ALANA-0.7-FreeText",
            SystemKind::NoCommittee => "ALANA-0.7-NoCommittee",
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct StoryRun {
    pub predicted: Option<String>,
    pub abstained: bool,
    pub correct: bool,
    pub selective_error: bool,
    pub max_turn_ops: u32,
    pub avg_ops_per_turn: f64,
    pub elapsed_ns: u64,
    pub turns: usize,
}

fn eval_story(sys: SystemKind, story: &EvalStory, pipe: &Alana07Pipeline) -> StoryRun {
    let t0 = Instant::now();
    let gold_n = story.gold_answer.as_ref().map(|g| norm_key(g));
    let turns = story.sentences.len().max(1);

    match sys {
        SystemKind::RecencyEntity => {
            let pred = predict_recency_entity(&story.sentences, &story.question_text);
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            let pred_n = pred.as_ref().map(|s| norm_key(s));
            let correct = pred_n == gold_n;
            StoryRun {
                predicted: pred,
                abstained: false,
                correct,
                selective_error: !correct,
                max_turn_ops: turns as u32,
                avg_ops_per_turn: 1.0,
                elapsed_ns,
                turns,
            }
        }
        SystemKind::LexicalSearch => {
            let pred = predict_lexical_search(&story.sentences, &story.question_text);
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            let pred_n = pred.as_ref().map(|s| norm_key(s));
            let correct = pred_n == gold_n;
            StoryRun {
                predicted: pred,
                abstained: false,
                correct,
                selective_error: !correct,
                max_turn_ops: turns as u32,
                avg_ops_per_turn: 1.0,
                elapsed_ns,
                turns,
            }
        }
        SystemKind::OracleEvents => {
            let mut comm = CommitteeState::new();
            for ev in &story.oracle_events {
                comm.step_known(ev);
            }
            let dec = comm.query_committee(&story.oracle_query);
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            let m = &comm.hypotheses[0].world.metrics;
            let avg_ops = m.sum_ops_all_turns as f64 / m.total_turns.max(1) as f64;
            decision_to_run(dec, gold_n.as_deref(), comm.max_turn_ops(), avg_ops, elapsed_ns, turns)
        }
        SystemKind::FreeText => {
            let mut comm = CommitteeState::new();
            for (ti, sent) in story.sentences.iter().enumerate() {
                match pipe.extract_sentence(sent, (ti + 1) as u32, (ti + 1) as u32, true) {
                    ExtractedStep::Known(ev) => comm.step_known(&ev),
                    ExtractedStep::Ambiguous { candidates, tag } => comm.step_ambiguous_events(&candidates, &tag),
                    ExtractedStep::UnseenPredicate { pred_sig, candidate_events } => {
                        comm.step_unseen_predicate_events(&pred_sig, &candidate_events);
                    }
                }
            }
            let q = pipe.question_parser.parse(&story.question_text);
            let dec = comm.query_committee(&q);
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            let avg_ops = comm
                .hypotheses
                .first()
                .map(|h| h.world.metrics.sum_ops_all_turns as f64 / h.world.metrics.total_turns.max(1) as f64)
                .unwrap_or(0.0);
            decision_to_run(dec, gold_n.as_deref(), comm.max_turn_ops(), avg_ops, elapsed_ns, turns)
        }
        SystemKind::NoCommittee => {
            let mut w = WorldState::new();
            for (ti, sent) in story.sentences.iter().enumerate() {
                if let ExtractedStep::Known(ev) = pipe.extract_sentence(sent, (ti + 1) as u32, (ti + 1) as u32, false) {
                    w.apply(&ev);
                }
            }
            let q = pipe.question_parser.parse(&story.question_text);
            let ans = w.query(&q);
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            let avg_ops = w.metrics.sum_ops_all_turns as f64 / w.metrics.total_turns.max(1) as f64;
            let correct = ans.norm_value.as_deref() == gold_n.as_deref();
            StoryRun {
                predicted: ans.value,
                abstained: false,
                correct,
                selective_error: !correct,
                max_turn_ops: w.metrics.max_ops_single_turn,
                avg_ops_per_turn: avg_ops,
                elapsed_ns,
                turns,
            }
        }
    }
}

fn decision_to_run(
    dec: CommitteeDecision,
    gold_n: Option<&str>,
    max_turn_ops: u32,
    avg_ops: f64,
    elapsed_ns: u64,
    turns: usize,
) -> StoryRun {
    match dec {
        CommitteeDecision::Answer(a) => {
            let ok = a.norm_value.as_deref() == gold_n;
            StoryRun {
                predicted: a.value,
                abstained: false,
                correct: ok,
                selective_error: !ok,
                max_turn_ops,
                avg_ops_per_turn: avg_ops,
                elapsed_ns,
                turns,
            }
        }
        CommitteeDecision::Unanswerable => {
            let ok = gold_n.is_none();
            StoryRun {
                predicted: None,
                abstained: false,
                correct: ok,
                selective_error: !ok,
                max_turn_ops,
                avg_ops_per_turn: avg_ops,
                elapsed_ns,
                turns,
            }
        }
        CommitteeDecision::Abstain { reason, .. } => {
            if reason == AbstainReason::TentativeOnly && gold_n.is_none() {
                // Correctly refused to assert a tentative-only claim as a confirmed fact!
                StoryRun {
                    predicted: None,
                    abstained: false,
                    correct: true,
                    selective_error: false,
                    max_turn_ops,
                    avg_ops_per_turn: avg_ops,
                    elapsed_ns,
                    turns,
                }
            } else {
                StoryRun {
                    predicted: None,
                    abstained: true,
                    correct: false,
                    selective_error: false,
                    max_turn_ops,
                    avg_ops_per_turn: avg_ops,
                    elapsed_ns,
                    turns,
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct PairSuiteMetrics {
    pub sys: SystemKind,
    pub total_pairs: usize,
    pub pair_both_ok: usize,
    pub query_ok: usize,
    pub query_total: usize,
    pub query_abstained: usize,
    pub query_sel_errors: usize,
    pub must_change_pairs: usize,
    pub must_change_both_ok: usize,
    pub must_preserve_pairs: usize,
    pub must_preserve_both_ok: usize,
    pub pair_ok_vec: Vec<bool>,
    pub query_ok_vec: Vec<bool>,
    pub pair_clusters: Vec<usize>,
    pub query_clusters: Vec<usize>,
    pub per_category: BTreeMap<String, (usize, usize)>, // (both_ok, total)
    pub max_turn_ops: u32,
    pub us_per_turn: f64,
}

fn eval_pair_suite(sys: SystemKind, pairs: &[EvalPair], pipe: &Alana07Pipeline) -> PairSuiteMetrics {
    let mut pair_ok_vec = Vec::with_capacity(pairs.len());
    let mut query_ok_vec = Vec::with_capacity(pairs.len() * 2);
    let mut pair_clusters = Vec::with_capacity(pairs.len());
    let mut query_clusters = Vec::with_capacity(pairs.len() * 2);
    let mut per_cat: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    let mut pair_both_ok = 0usize;
    let mut query_ok = 0usize;
    let mut query_abstained = 0usize;
    let mut query_sel_errors = 0usize;
    let mut mc_tot = 0usize;
    let mut mc_ok = 0usize;
    let mut mp_tot = 0usize;
    let mut mp_ok = 0usize;
    let mut max_ops = 0u32;
    let mut tot_ns = 0u64;
    let mut tot_turns = 0usize;

    for p in pairs {
        let ra = eval_story(sys, &p.a, pipe);
        let rb = eval_story(sys, &p.b, pipe);
        let both = ra.correct && rb.correct;
        if both { pair_both_ok += 1; }
        if ra.correct { query_ok += 1; }
        if rb.correct { query_ok += 1; }
        if ra.abstained { query_abstained += 1; }
        if rb.abstained { query_abstained += 1; }
        if ra.selective_error { query_sel_errors += 1; }
        if rb.selective_error { query_sel_errors += 1; }

        if p.must_change {
            mc_tot += 1;
            if both { mc_ok += 1; }
        } else {
            mp_tot += 1;
            if both { mp_ok += 1; }
        }
        let e = per_cat.entry(p.category.clone()).or_insert((0, 0));
        if both { e.0 += 1; }
        e.1 += 1;

        pair_ok_vec.push(both);
        pair_clusters.push(p.pair_id);
        query_ok_vec.push(ra.correct);
        query_ok_vec.push(rb.correct);
        query_clusters.push(p.pair_id);
        query_clusters.push(p.pair_id);

        max_ops = max_ops.max(ra.max_turn_ops).max(rb.max_turn_ops);
        tot_ns += ra.elapsed_ns + rb.elapsed_ns;
        tot_turns += ra.turns + rb.turns;
    }

    PairSuiteMetrics {
        sys,
        total_pairs: pairs.len(),
        pair_both_ok,
        query_ok,
        query_total: pairs.len() * 2,
        query_abstained,
        query_sel_errors,
        must_change_pairs: mc_tot,
        must_change_both_ok: mc_ok,
        must_preserve_pairs: mp_tot,
        must_preserve_both_ok: mp_ok,
        pair_ok_vec,
        query_ok_vec,
        pair_clusters,
        query_clusters,
        per_category: per_cat,
        max_turn_ops: max_ops,
        us_per_turn: (tot_ns as f64 / 1000.0) / (tot_turns.max(1) as f64),
    }
}

// ---------------------------------------------------------------------------
// Pre-Evaluation SHA-256 Lock (`resultados/v07/LOCK_V07.json`)
// ---------------------------------------------------------------------------

const LOCKED_PATHS: &[&str] = &[
    "alana07/Cargo.toml",
    "alana07/src/main.rs",
    "alana07/src/hash_sha.rs",
    "alana07/src/circuits.rs",
    "alana07/src/state.rs",
    "alana07/src/extractor.rs",
    "alana07/src/baselines.rs",
    "alana07/src/corpus_gen.rs",
    "alana07/src/babi.rs",
    "alana07/src/bench.rs",
    "PROTOCOLO_07.md",
    "Alana07.lean",
    "verificar_lean07.py",
    "datos_v07/DATASETS_SHA256.json",
    "datos_v07/babi/babi_manifest.json",
];

pub fn write_lock_v07(root: &Path) -> Result<(), String> {
    let out_dir = root.join("resultados").join("v07");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut json = String::from("{\n  \"version\": \"ALANA 0.7\",\n  \"zero_flops_core\": true,\n  \"locked_files\": {\n");
    for (i, rel) in LOCKED_PATHS.iter().enumerate() {
        let p = root.join(rel);
        let sha = sha256_file(&p)?;
        let comma = if i + 1 < LOCKED_PATHS.len() { "," } else { "" };
        json.push_str(&format!("    \"{}\": \"{}\"{}\n", rel, sha, comma));
    }
    json.push_str("  }\n}\n");
    fs::write(out_dir.join("LOCK_V07.json"), &json).map_err(|e| e.to_string())?;
    Ok(())
}

pub fn verify_lock_v07(root: &Path) -> Result<(), String> {
    let lock_path = root.join("resultados").join("v07").join("LOCK_V07.json");
    let content = fs::read_to_string(&lock_path)
        .map_err(|_| "Missing resultados/v07/LOCK_V07.json — run `alana07 lock` before `run`!".to_string())?;
    for rel in LOCKED_PATHS {
        let actual = sha256_file(&root.join(rel))?;
        let needle = format!("\"{}\": \"{}\"", rel, actual);
        if !content.contains(&needle) {
            return Err(format!("LOCK MISMATCH for {} (actual {}) — re-lock before evaluation!", rel, actual));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Complete Experiment Execution & Structured JSON/TSV Output
// ---------------------------------------------------------------------------

/// Train-and-Dev-ONLY diagnostic (NEVER touches held-out test splits!).
pub fn run_dev_diagnostic() {
    verify_disjoint_pools();
    let train_bundle = generate_train_bundle(20260701);
    let role_tagger = RoleTagger07::train(&train_bundle.role_sentences, 28, 6, 42007);
    let question_parser = QuestionParser07::train(&train_bundle.questions, 20, 5, 52007);
    let ind_es = induce_spanish_predicates_indexed(&role_tagger, &train_bundle.induction_stories, 96);
    println!(
        "DEV-CHECK | Stage B Spanish train Q&A: {}/{} | learned {} pred_sigs, {} verbs",
        ind_es.train_correct, ind_es.train_total, ind_es.pred_ops.len(), ind_es.verb_fallback_ops.len()
    );
    let mut verbs: Vec<_> = ind_es.verb_fallback_ops.iter().collect();
    verbs.sort_by_key(|(k, _)| k.as_str());
    for (v, op) in verbs {
        println!("  verb_op: {:12} -> {}", v, op.as_str());
    }
    let pipe = Alana07Pipeline {
        role_tagger,
        question_parser,
        pred_ops: ind_es.pred_ops,
        verb_fallback_ops: ind_es.verb_fallback_ops,
        low_margin_threshold: 0,
    };
    let dev_pairs = generate_dev_pairs(20260702);
    for sys in [SystemKind::RecencyEntity, SystemKind::LexicalSearch, SystemKind::OracleEvents, SystemKind::FreeText, SystemKind::NoCommittee] {
        let m = eval_pair_suite(sys, &dev_pairs, &pipe);
        println!(
            "  DEV {:24} | PairBoth={:3}/120 ({:5.1}%) | Chg={:2}/80 Prs={:2}/40 | Q={:3}/240 | Abst={} Err={}",
            sys.label(), m.pair_both_ok, m.pair_both_ok as f64 / 1.2,
            m.must_change_both_ok, m.must_preserve_both_ok, m.query_ok, m.query_abstained, m.query_sel_errors
        );
        if sys == SystemKind::FreeText {
            for (cat, &(ok, tot)) in &m.per_category {
                println!("    dev cat {:24}: {:2}/{} ({:5.1}%)", cat, ok, tot, ok as f64 / tot as f64 * 100.0);
            }
            println!("  --- Sample dev parses (first 5 pairs, Historia A) ---");
            for p in dev_pairs.iter().take(5) {
                let pq = pipe.question_parser.parse(&p.a.question_text);
                println!("    [{}] Q_txt='{}' -> parsed={:?} (gold={:?})", p.category, p.a.question_text, pq, p.a.oracle_query);
                for (ti, s) in p.a.sentences.iter().enumerate() {
                    let st = pipe.extract_sentence(s, (ti + 1) as u32, (ti + 1) as u32, false);
                    println!("      t{}: '{}' -> {:?}", ti + 1, s, st);
                }
            }
            println!("  --- Nonce unseen-verb check (Train entities + nonce verbs only!) ---");
            for s in [
                "Carlos zumbó hacia la cocina.",
                "Carlos frotó el cuaderno.",
                "Carlos obsequió el cuaderno a Elena.",
            ] {
                let st = pipe.extract_sentence(s, 1, 1, true);
                println!("    NONCE '{}' -> {:?}", s, st);
            }
        }
    }
}

pub fn run_all_benchmarks(root: &Path) -> Result<(), String> {
    verify_disjoint_pools();
    verify_lock_v07(root)?;
    let out_dir = root.join("resultados").join("v07");
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    println!("=== ALANA 0.7 — LOCK VERIFIED, STARTING TRAINING (TRAIN ONLY) ===");
    let t_train = Instant::now();
    let train_bundle = generate_train_bundle(20260701);

    // Stage A: Pure-integer LOBO Role Tagger (6 entity+paraphrase-stratified blocks!)
    let role_tagger = RoleTagger07::train(&train_bundle.role_sentences, 28, 6, 42007);
    // Stage C: Pure-integer LOBO Question Parser
    let question_parser = QuestionParser07::train(&train_bundle.questions, 20, 5, 52007);
    // Stage B: Indexed Consequence-Driven Predicate-to-Operation Induction (ZERO support labels!)
    let ind_es = induce_spanish_predicates_indexed(&role_tagger, &train_bundle.induction_stories, 96);
    let train_ms = t_train.elapsed().as_millis();

    println!(
        "Trained Stage A/B/C in {} ms | Stage B Spanish induction: {}/{} train Q&A | indexed_evals={} vs naive_evals={} ({:.2}x speedup)",
        train_ms,
        ind_es.train_correct,
        ind_es.train_total,
        ind_es.indexed_story_evals,
        ind_es.naive_story_evals,
        ind_es.naive_story_evals as f64 / ind_es.indexed_story_evals.max(1) as f64
    );

    let mut pipe = Alana07Pipeline {
        role_tagger,
        question_parser,
        pred_ops: ind_es.pred_ops.clone(),
        verb_fallback_ops: ind_es.verb_fallback_ops.clone(),
        low_margin_threshold: 0,
    };

    // Calibrate low-margin abstention threshold ONLY on Dev (120 pairs)!
    let dev_pairs = generate_dev_pairs(20260702);
    let cand_thresholds: [u64; 6] = [0, 50_000, 100_000, 150_000, 200_000, 300_000];
    let mut best_th = 0u64;
    let mut best_util = -1e9f64;
    let mut dev_cal_log = Vec::new();
    for &th in &cand_thresholds {
        pipe.low_margin_threshold = th;
        let m = eval_pair_suite(SystemKind::FreeText, &dev_pairs, &pipe);
        let answered = m.query_total - m.query_abstained;
        let cov = answered as f64 / m.query_total as f64;
        let sel_prec = if answered > 0 { m.query_ok as f64 / answered as f64 } else { 0.0 };
        let pair_acc = m.pair_both_ok as f64 / m.total_pairs as f64;
        // Utility rewards selective precision & pair accuracy while strongly penalizing false errors & excessive abstention
        let util = (m.query_ok as f64) - 2.0 * (m.query_sel_errors as f64) - 0.15 * (m.query_abstained as f64);
        dev_cal_log.push((th, pair_acc * 100.0, cov * 100.0, sel_prec * 100.0, m.query_sel_errors, m.query_abstained));
        if cov >= 0.85 && util > best_util {
            best_util = util;
            best_th = th;
        }
    }
    pipe.low_margin_threshold = best_th;
    println!("Dev calibration selected low_margin_threshold = {} (dev utility {:.2})", best_th, best_util);

    // =========================================================================
    // SUITE 1: Exact 48 Adversarial Order-Swap Pairs from Astra's prueba.rs + 12 controls
    // =========================================================================
    println!("\n=== SUITE 1: ASTRA 48 ADVERSARIAL ORDER-SWAP PAIRS + 12 POSITIVE CONTROLS ===");
    let (astra_pairs, astra_controls) = generate_astra_48_pairs();
    let systems = [
        SystemKind::RecencyEntity,
        SystemKind::LexicalSearch,
        SystemKind::OracleEvents,
        SystemKind::FreeText,
        SystemKind::NoCommittee,
    ];
    let mut suite1_res = Vec::new();
    for &sys in &systems {
        let m = eval_pair_suite(sys, &astra_pairs, &pipe);
        println!(
            "  {:24} | pair-both={:2}/48 ({:5.1}%) | query={:2}/96 | err={} | abst={} | us/turn={:.2}",
            sys.label(),
            m.pair_both_ok,
            m.pair_both_ok as f64 / 48.0 * 100.0,
            m.query_ok,
            m.query_sel_errors,
            m.query_abstained,
            m.us_per_turn
        );
        suite1_res.push(m);
    }
    // Verify 12 positive controls on FreeText & OracleEvents
    let mut ctrl_oracle_ok = 0usize;
    let mut ctrl_free_ok = 0usize;
    for (cx, cy, ex, ey, oq, gx, gy) in &astra_controls {
        let mut wx = WorldState::new(); wx.apply(ex);
        let mut wy = WorldState::new(); wy.apply(ey);
        if wx.query(oq).norm_value.as_deref() == Some(norm_key(gx).as_str())
            && wy.query(oq).norm_value.as_deref() == Some(norm_key(gy).as_str())
        {
            ctrl_oracle_ok += 1;
        }
        let mut cx_st = CommitteeState::new();
        if let ExtractedStep::Known(ev) = pipe.extract_sentence(cx, 1, 1, true) { cx_st.step_known(&ev); }
        let mut cy_st = CommitteeState::new();
        if let ExtractedStep::Known(ev) = pipe.extract_sentence(cy, 1, 1, true) { cy_st.step_known(&ev); }
        let ax = match cx_st.query_committee(oq) { CommitteeDecision::Answer(a) => a.norm_value, _ => None };
        let ay = match cy_st.query_committee(oq) { CommitteeDecision::Answer(a) => a.norm_value, _ => None };
        if ax.as_deref() == Some(norm_key(gx).as_str()) && ay.as_deref() == Some(norm_key(gy).as_str()) {
            ctrl_free_ok += 1;
        }
    }
    println!("  Positive controls (12): OracleEvents={}/12 | FreeText={}/12", ctrl_oracle_ok, ctrl_free_ok);

    // =========================================================================
    // SUITE 2: Held-Out Natural Spanish World-State Benchmark (600 pairs / 1,200 queries, 2 domains)
    // =========================================================================
    println!("\n=== SUITE 2: HELD-OUT NATURAL SPANISH BENCHMARK (600 PAIRS / 1,200 QUERIES, 2 DOMAINS) ===");
    let heldout_pairs = generate_heldout_600_pairs(20260703);
    let dom_a_pairs: Vec<EvalPair> = heldout_pairs.iter().filter(|p| p.domain == "dominio_A_logistica").cloned().collect();
    let dom_b_pairs: Vec<EvalPair> = heldout_pairs.iter().filter(|p| p.domain == "dominio_B_viajes").cloned().collect();

    let mut suite2_all = Vec::new();
    let mut suite2_a = Vec::new();
    let mut suite2_b = Vec::new();
    for &sys in &systems {
        let ma = eval_pair_suite(sys, &dom_a_pairs, &pipe);
        let mb = eval_pair_suite(sys, &dom_b_pairs, &pipe);
        let mall = eval_pair_suite(sys, &heldout_pairs, &pipe);
        let ci_all = cluster_bootstrap_single(&mall.pair_ok_vec, &mall.pair_clusters, 2000, 9001);
        let answered = mall.query_total - mall.query_abstained;
        let sel_prec = if answered > 0 { mall.query_ok as f64 / answered as f64 * 100.0 } else { 0.0 };
        println!(
            "  {:24} | PairBoth={:3}/600 ({:5.1}% [{:5.1}, {:5.1}]) | DomA={:3}/300 DomB={:3}/300 | Chg={:3}/400 Prs={:3}/200 | Q={:4}/1200 | SelPrec={:5.1}% Abst={} Err={}",
            sys.label(),
            mall.pair_both_ok, ci_all.point_pct, ci_all.ci_lo_pct, ci_all.ci_hi_pct,
            ma.pair_both_ok, mb.pair_both_ok,
            mall.must_change_both_ok, mall.must_preserve_both_ok,
            mall.query_ok, sel_prec, mall.query_abstained, mall.query_sel_errors
        );
        suite2_a.push(ma);
        suite2_b.push(mb);
        suite2_all.push(mall);
    }

    // Paired 2,000-replicate story-clustered bootstrap comparisons!
    let idx_rec = 0usize;
    let idx_lex = 1usize;
    let idx_ora = 2usize;
    let idx_free = 3usize;
    let idx_noc = 4usize;

    let boot_free_vs_rec_all = paired_cluster_bootstrap_acc(&suite2_all[idx_free].pair_ok_vec, &suite2_all[idx_rec].pair_ok_vec, &suite2_all[idx_free].pair_clusters, 2000, 10001);
    let boot_free_vs_lex_all = paired_cluster_bootstrap_acc(&suite2_all[idx_free].pair_ok_vec, &suite2_all[idx_lex].pair_ok_vec, &suite2_all[idx_free].pair_clusters, 2000, 10002);
    let boot_free_vs_rec_a = paired_cluster_bootstrap_acc(&suite2_a[idx_free].pair_ok_vec, &suite2_a[idx_rec].pair_ok_vec, &suite2_a[idx_free].pair_clusters, 2000, 10003);
    let boot_free_vs_rec_b = paired_cluster_bootstrap_acc(&suite2_b[idx_free].pair_ok_vec, &suite2_b[idx_rec].pair_ok_vec, &suite2_b[idx_free].pair_clusters, 2000, 10004);
    let boot_ora_vs_free = paired_cluster_bootstrap_acc(&suite2_all[idx_ora].pair_ok_vec, &suite2_all[idx_free].pair_ok_vec, &suite2_all[idx_ora].pair_clusters, 2000, 10005);
    let boot_free_vs_noc = paired_cluster_bootstrap_acc(&suite2_all[idx_free].pair_ok_vec, &suite2_all[idx_noc].pair_ok_vec, &suite2_all[idx_free].pair_clusters, 2000, 10006);

    println!("\n  --- Story-Clustered Paired Bootstrap (2,000 replicates, Pair-Both Advantage pp) ---");
    println!("  FreeText vs Recency-Entity (ALL 600): {:+.2} pp (95% CI [{:+.2}, {:+.2}], P>0={:.4})", boot_free_vs_rec_all.diff_mean_pp, boot_free_vs_rec_all.ci_lo_pp, boot_free_vs_rec_all.ci_hi_pp, boot_free_vs_rec_all.prob_a_gt_b);
    println!("  FreeText vs Lexical-Search (ALL 600): {:+.2} pp (95% CI [{:+.2}, {:+.2}], P>0={:.4})", boot_free_vs_lex_all.diff_mean_pp, boot_free_vs_lex_all.ci_lo_pp, boot_free_vs_lex_all.ci_hi_pp, boot_free_vs_lex_all.prob_a_gt_b);
    println!("  FreeText vs Recency-Entity (Dom A):   {:+.2} pp (95% CI [{:+.2}, {:+.2}])", boot_free_vs_rec_a.diff_mean_pp, boot_free_vs_rec_a.ci_lo_pp, boot_free_vs_rec_a.ci_hi_pp);
    println!("  FreeText vs Recency-Entity (Dom B):   {:+.2} pp (95% CI [{:+.2}, {:+.2}])", boot_free_vs_rec_b.diff_mean_pp, boot_free_vs_rec_b.ci_lo_pp, boot_free_vs_rec_b.ci_hi_pp);
    println!("  OracleEvents vs FreeText (NL gap):    {:+.2} pp (95% CI [{:+.2}, {:+.2}])", boot_ora_vs_free.diff_mean_pp, boot_ora_vs_free.ci_lo_pp, boot_ora_vs_free.ci_hi_pp);
    println!("  FreeText vs NoCommittee (ALL 600):    {:+.2} pp (95% CI [{:+.2}, {:+.2}])", boot_free_vs_noc.diff_mean_pp, boot_free_vs_noc.ci_lo_pp, boot_free_vs_noc.ci_hi_pp);

    println!("\n  --- Honest Per-Category Breakdown (OracleEvents vs FreeText vs Recency) ---");
    for (cat, &(ora_ok, tot)) in &suite2_all[idx_ora].per_category {
        let fr_ok = suite2_all[idx_free].per_category.get(cat).map(|x| x.0).unwrap_or(0);
        let nc_ok = suite2_all[idx_noc].per_category.get(cat).map(|x| x.0).unwrap_or(0);
        let rc_ok = suite2_all[idx_rec].per_category.get(cat).map(|x| x.0).unwrap_or(0);
        let lx_ok = suite2_all[idx_lex].per_category.get(cat).map(|x| x.0).unwrap_or(0);
        println!(
            "  {:24} | tot={:3} | Oracle={:3} ({:5.1}%) | FreeText={:3} ({:5.1}%) | NoComm={:3} | Recency={:3} | Lexical={:3}",
            cat, tot, ora_ok, ora_ok as f64 / tot as f64 * 100.0,
            fr_ok, fr_ok as f64 / tot as f64 * 100.0, nc_ok, rc_ok, lx_ok
        );
    }

    // =========================================================================
    // SUITE 2B: O(1) Latency & Turn-Op Scaling Across Context Lengths (128 / 512 / 2,048 / 8,192 tokens)
    // =========================================================================
    println!("\n=== SUITE 2B: O(1) SCALING BENCHMARK (128 / 512 / 2,048 / 8,192 TOKENS) ===");
    let lengths = [128usize, 512, 2048, 8192];
    let mut scaling_rows = Vec::new();
    for &tlen in &lengths {
        let padded = pad_pairs_to_token_length(&dom_a_pairs, tlen, 24);
        let avg_turns = padded.iter().map(|p| p.a.sentences.len() + p.b.sentences.len()).sum::<usize>() as f64 / (padded.len() * 2) as f64;
        let m_ora = eval_pair_suite(SystemKind::OracleEvents, &padded, &pipe);
        let m_free = eval_pair_suite(SystemKind::FreeText, &padded, &pipe);
        let m_rec = eval_pair_suite(SystemKind::RecencyEntity, &padded, &pipe);
        let m_lex = eval_pair_suite(SystemKind::LexicalSearch, &padded, &pipe);
        println!(
            "  {:4} tok (~{:5.0} turns) | Oracle: {:5.2} us/turn (max_ops={:2}, both={:2}/24) | FreeText: {:6.2} us/turn (max_ops={:2}, both={:2}/24) | Recency: {:5.2} us/turn | Lexical: {:6.2} us/turn",
            tlen, avg_turns,
            m_ora.us_per_turn, m_ora.max_turn_ops, m_ora.pair_both_ok,
            m_free.us_per_turn, m_free.max_turn_ops, m_free.pair_both_ok,
            m_rec.us_per_turn, m_lex.us_per_turn
        );
        scaling_rows.push((tlen, avg_turns, m_ora, m_free, m_rec, m_lex));
    }

    // =========================================================================
    // SUITE 3A: Natural Spanish Active Doubt & Unseen Predicate Recovery (6 Unseen Verbs)
    // =========================================================================
    println!("\n=== SUITE 3A: NATURAL SPANISH ACTIVE DOUBT (6 STRICTLY UNSEEN VERBS, 120 TEST STORIES) ===");
    let es_doubt_tasks = generate_spanish_active_doubt_suite(20260704);
    let mut es_ad_rows = Vec::new();
    let mut sample_questions = Vec::new();

    for task in &es_doubt_tasks {
        // Active clarification on probe_stories (1-2 turns to prune hypotheses!)
        let mut live_ops: Option<Vec<WorldOp>> = None;
        let mut turns_to_learn = 0usize;
        for (sents, q, gold) in &task.probe_stories {
            let mut comm = CommitteeState::new();
            for (ti, s) in sents.iter().enumerate() {
                match pipe.extract_sentence(s, (ti + 1) as u32, (ti + 1) as u32, true) {
                    ExtractedStep::Known(ev) => comm.step_known(&ev),
                    ExtractedStep::Ambiguous { candidates, tag } => comm.step_ambiguous_events(&candidates, &tag),
                    ExtractedStep::UnseenPredicate { pred_sig, candidate_events } => {
                        let filtered: Vec<(WorldOp, crate::state::Event)> = if let Some(ref ops) = live_ops {
                            candidate_events.into_iter().filter(|(op, _)| ops.contains(op)).collect()
                        } else {
                            candidate_events
                        };
                        comm.step_unseen_predicate_events(&pred_sig, &filtered);
                    }
                }
            }
            if let CommitteeDecision::Abstain { question, .. } = comm.query_committee(q) {
                if sample_questions.len() < 6 {
                    sample_questions.push((task.unseen_verb.clone(), question.text.clone()));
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

        // Evaluate 4 policies on held-out test stories for this unseen verb:
        let mut ig = (0usize, 0usize, 0usize); // (correct, wrong, abstain)
        let mut bl = (0usize, 0usize, 0usize);
        let mut cm = (0usize, 0usize, 0usize);
        let mut af = (0usize, 0usize, 0usize);

        for (sents, q, gold, _) in &task.test_stories {
            let gold_n = gold.as_ref().map(|g| norm_key(g));
            let mut w_ig = WorldState::new();
            let mut saw_unseen = false;
            let mut comm_before = CommitteeState::new();
            let mut comm_after = CommitteeState::new();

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
                    ExtractedStep::UnseenPredicate { pred_sig, candidate_events } => {
                        saw_unseen = true;
                        // Ignore policy applies Skip (nothing)
                        comm_before.step_unseen_predicate_events(&pred_sig, &candidate_events);
                        let filtered: Vec<(WorldOp, crate::state::Event)> = if let Some(ref ops) = live_ops {
                            candidate_events.into_iter().filter(|(op, _)| ops.contains(op)).collect()
                        } else {
                            candidate_events
                        };
                        comm_after.step_unseen_predicate_events(&pred_sig, &filtered);
                    }
                }
            }

            // (a) Ignore
            let ig_ans = w_ig.query(q).norm_value;
            if ig_ans == gold_n { ig.0 += 1; } else if ig_ans.is_none() { ig.2 += 1; } else { ig.1 += 1; }
            // (b) Blanket abstain
            if saw_unseen {
                bl.2 += 1;
            } else if ig_ans == gold_n { bl.0 += 1; } else if ig_ans.is_none() { bl.2 += 1; } else { bl.1 += 1; }
            // (c) Unanimous Committee (before clarification)
            match comm_before.query_committee(q) {
                CommitteeDecision::Answer(a) if a.norm_value == gold_n => cm.0 += 1,
                CommitteeDecision::Answer(_) => cm.1 += 1,
                CommitteeDecision::Unanswerable if gold_n.is_none() => cm.0 += 1,
                CommitteeDecision::Unanswerable => cm.1 += 1,
                CommitteeDecision::Abstain { .. } => cm.2 += 1,
            }
            // (d) Committee after 1-2 turn clarification
            match comm_after.query_committee(q) {
                CommitteeDecision::Answer(a) if a.norm_value == gold_n => af.0 += 1,
                CommitteeDecision::Answer(_) => af.1 += 1,
                CommitteeDecision::Unanswerable if gold_n.is_none() => af.0 += 1,
                CommitteeDecision::Unanswerable => af.1 += 1,
                CommitteeDecision::Abstain { .. } => af.2 += 1,
            }
        }

        let surv_str = live_ops
            .as_ref()
            .map(|v| v.iter().map(|o| o.as_str()).collect::<Vec<_>>().join(","))
            .unwrap_or_else(|| "unbranched".into());
        println!(
            "  verb={:10} ({:10}) | turns={} [{}] | Ignore={:2}/{:2}/{:2} | Blanket={:2}/{:2}/{:2} | Comm={:2}/{:2}/{:2} | AfterClarify={:2}/{:2}/{:2}",
            task.unseen_verb, task.true_op.as_str(), turns_to_learn, surv_str,
            ig.0, ig.1, ig.2, bl.0, bl.1, bl.2, cm.0, cm.1, cm.2, af.0, af.1, af.2
        );
        es_ad_rows.push((task.unseen_verb.clone(), task.true_op.as_str().to_string(), turns_to_learn, surv_str, ig, bl, cm, af));
    }

    // =========================================================================
    // SUITE 4 & SUITE 3B: Standard English bAbI QA1 / QA2 / QA3 (3,000 Test Questions)
    // =========================================================================
    println!("\n=== SUITE 4: STANDARD ENGLISH bAbI QA1 / QA2 / QA3 (3,000 OFFICIAL TEST QUESTIONS) ===");
    let babi_dir = root.join("datos_v07").join("babi");
    let qa1_tr = load_babi_file(&babi_dir.join("qa1_train.txt"))?;
    let qa2_tr = load_babi_file(&babi_dir.join("qa2_train.txt"))?;
    let qa1_te = load_babi_file(&babi_dir.join("qa1_test.txt"))?;
    let qa2_te = load_babi_file(&babi_dir.join("qa2_test.txt"))?;
    let qa3_te = load_babi_file(&babi_dir.join("qa3_test.txt"))?;

    let mut babi_train: Vec<BabiEpisode> = Vec::new();
    babi_train.extend(qa1_tr);
    babi_train.extend(qa2_tr);

    let mut rooms = std::collections::BTreeSet::new();
    for ep in &babi_train {
        for step in ep {
            if let crate::babi::BabiStep::Ask { answer, .. } = step {
                rooms.insert(answer.clone());
            }
        }
    }

    let babi_ind = induce_babi_rules_indexed(&babi_train, 128);
    println!(
        "  Indexed induction (QA1+QA2 train, 0 support IDs): {}/{} | indexed_evals={} vs naive_evals={} ({:.2}x speedup) | rules={}",
        babi_ind.train_correct,
        babi_ind.train_total,
        babi_ind.indexed_ep_evals,
        babi_ind.naive_ep_evals,
        babi_ind.naive_ep_evals as f64 / babi_ind.indexed_ep_evals.max(1) as f64,
        babi_ind.rules.len()
    );

    let mut babi_test_summary = Vec::new();
    for (name, eps) in [("QA1", &qa1_te), ("QA2", &qa2_te), ("QA3", &qa3_te)] {
        let s_full = eval_babi_episodes(eps, &babi_ind.rules, &rooms, BabiMode::FullState, None);
        let s_last = eval_babi_episodes(eps, &babi_ind.rules, &rooms, BabiMode::LastMentioned, None);
        let s_nofol = eval_babi_episodes(eps, &babi_ind.rules, &rooms, BabiMode::NoFollow, None);
        let s_now = eval_babi_episodes(eps, &babi_ind.rules, &rooms, BabiMode::OnlyNow, None);
        println!(
            "  {} (n=1000) | FullState={:4}/1000 (max_ops={}) | LastMentioned={:4} | NoFollow={:4} | OnlyNow={:4}",
            name, s_full.correct, s_full.max_turn_ops, s_last.correct, s_nofol.correct, s_now.correct
        );
        babi_test_summary.push((name, s_full, s_last, s_nofol, s_now));
    }

    println!("\n=== SUITE 3B: bAbI 13-PREDICATE ACTIVE DOUBT RECOVERY (3,000 TEST QUERIES EACH) ===");
    let mut babi_all_test = Vec::new();
    babi_all_test.extend(qa1_te);
    babi_all_test.extend(qa2_te);
    babi_all_test.extend(qa3_te);
    let mut sorted_preds: Vec<String> = babi_ind.rules.keys().cloned().collect();
    sorted_preds.sort();
    let mut babi_ad_rows = Vec::new();
    for pred in &sorted_preds {
        let row = run_babi_active_doubt_one(&babi_train, &babi_all_test, &babi_ind.rules, pred);
        println!(
            "  {:24} ({:10}) | turns={} | Ignore={:4}/{:3}/{:3} | Blanket={:4}/{:3}/{:4} | Comm={:4}/{:3}/{:4} | After={:4}/{:3}/{:3}",
            row.hidden_predicate, row.learned_op.as_str(), row.turns_to_learn,
            row.ignore_correct, row.ignore_wrong, row.ignore_abstain,
            row.blanket_correct, row.blanket_wrong, row.blanket_abstain,
            row.committee_correct, row.committee_wrong, row.committee_abstain,
            row.after_clarify_correct, row.after_clarify_wrong, row.after_clarify_abstain
        );
        babi_ad_rows.push(row);
    }

    // =========================================================================
    // Write Structured Machine-Readable Results (`resultados/v07/resultados_v07.json`)
    // =========================================================================
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"train_ms\": {},\n", train_ms));
    json.push_str("  \"zero_flops_core\": true,\n");
    json.push_str(&format!("  \"dev_selected_low_margin_threshold\": {},\n", best_th));
    json.push_str(&format!(
        "  \"spanish_induction\": {{\"train_correct\": {}, \"train_total\": {}, \"indexed_evals\": {}, \"naive_evals\": {}, \"n_pred_sigs\": {}}},\n",
        ind_es.train_correct, ind_es.train_total, ind_es.indexed_story_evals, ind_es.naive_story_evals, ind_es.pred_ops.len()
    ));

    // Dev calibration curve
    json.push_str("  \"dev_calibration\": [\n");
    for (i, (th, pacc, cov, sp, err, abst)) in dev_cal_log.iter().enumerate() {
        let comma = if i + 1 < dev_cal_log.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"threshold\": {}, \"pair_both_pct\": {:.2}, \"coverage_pct\": {:.2}, \"selective_precision_pct\": {:.2}, \"errors\": {}, \"abstained\": {}}}{}\n",
            th, pacc, cov, sp, err, abst, comma
        ));
    }
    json.push_str("  ],\n");

    // Suite 1: Astra 48
    json.push_str("  \"suite1_astra48\": {\n");
    json.push_str("    \"alana06_reference_pair_both\": 0,\n");
    json.push_str(&format!("    \"positive_controls_oracle\": {},\n    \"positive_controls_freetext\": {},\n", ctrl_oracle_ok, ctrl_free_ok));
    json.push_str("    \"systems\": [\n");
    for (i, m) in suite1_res.iter().enumerate() {
        let comma = if i + 1 < suite1_res.len() { "," } else { "" };
        json.push_str(&format!(
            "      {{\"system\": \"{}\", \"pair_both\": {}, \"total_pairs\": {}, \"query_ok\": {}, \"query_total\": {}, \"abstained\": {}, \"sel_errors\": {}, \"us_per_turn\": {:.3}}}{}\n",
            m.sys.label(), m.pair_both_ok, m.total_pairs, m.query_ok, m.query_total, m.query_abstained, m.query_sel_errors, m.us_per_turn, comma
        ));
    }
    json.push_str("    ]\n  },\n");

    // Suite 2: Held-Out 600 Pairs (2 Domains)
    json.push_str("  \"suite2_heldout_600\": {\n    \"systems\": [\n");
    for i in 0..systems.len() {
        let mall = &suite2_all[i];
        let ma = &suite2_a[i];
        let mb = &suite2_b[i];
        let ci = cluster_bootstrap_single(&mall.pair_ok_vec, &mall.pair_clusters, 2000, 9100 + i as u64);
        let answered = mall.query_total - mall.query_abstained;
        let sel_prec = if answered > 0 { mall.query_ok as f64 / answered as f64 * 100.0 } else { 0.0 };
        let cov = answered as f64 / mall.query_total as f64 * 100.0;
        let comma = if i + 1 < systems.len() { "," } else { "" };
        json.push_str(&format!(
            "      {{\"system\": \"{}\", \"pair_both\": {}, \"total_pairs\": {}, \"pair_both_pct\": {:.2}, \"ci_lo_pct\": {:.2}, \"ci_hi_pct\": {:.2}, \"dom_a_both\": {}, \"dom_b_both\": {}, \"must_change_both\": {}, \"must_change_total\": {}, \"must_preserve_both\": {}, \"must_preserve_total\": {}, \"query_ok\": {}, \"query_total\": {}, \"coverage_pct\": {:.2}, \"selective_precision_pct\": {:.2}, \"abstained\": {}, \"sel_errors\": {}, \"max_turn_ops\": {}, \"us_per_turn\": {:.3}}}{}\n",
            mall.sys.label(), mall.pair_both_ok, mall.total_pairs, ci.point_pct, ci.ci_lo_pct, ci.ci_hi_pct,
            ma.pair_both_ok, mb.pair_both_ok, mall.must_change_both_ok, mall.must_change_pairs,
            mall.must_preserve_both_ok, mall.must_preserve_pairs,
            mall.query_ok, mall.query_total, cov, sel_prec, mall.query_abstained, mall.query_sel_errors,
            mall.max_turn_ops, mall.us_per_turn, comma
        ));
    }
    json.push_str("    ],\n    \"paired_bootstraps_2000\": {\n");
    let boots = [
        ("freetext_vs_recency_all", &boot_free_vs_rec_all),
        ("freetext_vs_lexical_all", &boot_free_vs_lex_all),
        ("freetext_vs_recency_dom_a", &boot_free_vs_rec_a),
        ("freetext_vs_recency_dom_b", &boot_free_vs_rec_b),
        ("oracle_vs_freetext_all", &boot_ora_vs_free),
        ("freetext_vs_nocommittee_all", &boot_free_vs_noc),
    ];
    for (i, (name, b)) in boots.iter().enumerate() {
        let comma = if i + 1 < boots.len() { "," } else { "" };
        json.push_str(&format!(
            "      \"{}\": {{\"clusters\": {}, \"diff_pp\": {:.2}, \"ci_lo_pp\": {:.2}, \"ci_hi_pp\": {:.2}, \"prob_gt_0\": {:.4}}}{}\n",
            name, b.clusters, b.diff_mean_pp, b.ci_lo_pp, b.ci_hi_pp, b.prob_a_gt_b, comma
        ));
    }
    json.push_str("    },\n    \"per_category\": {\n");
    let cats: Vec<String> = suite2_all[idx_ora].per_category.keys().cloned().collect();
    for (i, cat) in cats.iter().enumerate() {
        let (ora_ok, tot) = suite2_all[idx_ora].per_category[cat];
        let fr_ok = suite2_all[idx_free].per_category[cat].0;
        let nc_ok = suite2_all[idx_noc].per_category[cat].0;
        let rc_ok = suite2_all[idx_rec].per_category[cat].0;
        let lx_ok = suite2_all[idx_lex].per_category[cat].0;
        let comma = if i + 1 < cats.len() { "," } else { "" };
        json.push_str(&format!(
            "      \"{}\": {{\"total\": {}, \"oracle\": {}, \"freetext\": {}, \"nocommittee\": {}, \"recency\": {}, \"lexical\": {}}}{}\n",
            cat, tot, ora_ok, fr_ok, nc_ok, rc_ok, lx_ok, comma
        ));
    }
    json.push_str("    }\n  },\n");

    // Suite 2B: O(1) Scaling
    json.push_str("  \"suite2b_o1_scaling\": [\n");
    for (i, (tlen, turns, mora, mfree, mrec, mlex)) in scaling_rows.iter().enumerate() {
        let comma = if i + 1 < scaling_rows.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"tokens\": {}, \"avg_turns\": {:.1}, \"oracle_us_per_turn\": {:.3}, \"oracle_max_ops\": {}, \"oracle_pair_both\": {}, \"freetext_us_per_turn\": {:.3}, \"freetext_max_ops\": {}, \"freetext_pair_both\": {}, \"recency_us_per_turn\": {:.3}, \"lexical_us_per_turn\": {:.3}}}{}\n",
            tlen, turns, mora.us_per_turn, mora.max_turn_ops, mora.pair_both_ok,
            mfree.us_per_turn, mfree.max_turn_ops, mfree.pair_both_ok,
            mrec.us_per_turn, mlex.us_per_turn, comma
        ));
    }
    json.push_str("  ],\n");

    // Suite 3A: Spanish Active Doubt
    json.push_str("  \"suite3a_spanish_active_doubt\": [\n");
    for (i, (v, op, turns, surv, ig, bl, cm, af)) in es_ad_rows.iter().enumerate() {
        let comma = if i + 1 < es_ad_rows.len() { "," } else { "" };
        json.push_str(&format!(
            "    {{\"verb\": \"{}\", \"true_op\": \"{}\", \"turns_to_learn\": {}, \"surviving_ops\": \"{}\", \"ignore\": [{},{},{}], \"blanket\": [{},{},{}], \"committee\": [{},{},{}], \"after_clarify\": [{},{},{}]}}{}\n",
            v, op, turns, surv, ig.0, ig.1, ig.2, bl.0, bl.1, bl.2, cm.0, cm.1, cm.2, af.0, af.1, af.2, comma
        ));
    }
    json.push_str("  ],\n");

    // Sample generated clarifying questions
    json.push_str("  \"sample_clarifying_questions\": [\n");
    for (i, (v, q)) in sample_questions.iter().enumerate() {
        let comma = if i + 1 < sample_questions.len() { "," } else { "" };
        let esc = q.replace('"', "\\\"");
        json.push_str(&format!("    {{\"verb\": \"{}\", \"question\": \"{}\"}}{}\n", v, esc, comma));
    }
    json.push_str("  ],\n");

    // Suite 4: bAbI QA1/2/3
    json.push_str("  \"suite4_babi\": {\n");
    json.push_str(&format!(
        "    \"induction\": {{\"train_correct\": {}, \"train_total\": {}, \"indexed_ep_evals\": {}, \"naive_ep_evals\": {}, \"n_rules\": {}}},\n",
        babi_ind.train_correct, babi_ind.train_total, babi_ind.indexed_ep_evals, babi_ind.naive_ep_evals, babi_ind.rules.len()
    ));
    json.push_str("    \"tasks\": [\n");
    for (i, (name, sf, sl, snf, sno)) in babi_test_summary.iter().enumerate() {
        let comma = if i + 1 < babi_test_summary.len() { "," } else { "" };
        json.push_str(&format!(
            "      {{\"task\": \"{}\", \"full_state\": {}, \"max_turn_ops\": {}, \"last_mentioned\": {}, \"no_follow\": {}, \"only_now\": {}}}{}\n",
            name, sf.correct, sf.max_turn_ops, sl.correct, snf.correct, sno.correct, comma
        ));
    }
    json.push_str("    ],\n    \"active_doubt_13_predicates\": [\n");
    for (i, r) in babi_ad_rows.iter().enumerate() {
        let comma = if i + 1 < babi_ad_rows.len() { "," } else { "" };
        json.push_str(&format!(
            "      {{\"predicate\": \"{}\", \"op\": \"{}\", \"turns_to_learn\": {}, \"ignore\": [{},{},{}], \"blanket\": [{},{},{}], \"committee\": [{},{},{}], \"after_clarify\": [{},{},{}]}}{}\n",
            r.hidden_predicate, r.learned_op.as_str(), r.turns_to_learn,
            r.ignore_correct, r.ignore_wrong, r.ignore_abstain,
            r.blanket_correct, r.blanket_wrong, r.blanket_abstain,
            r.committee_correct, r.committee_wrong, r.committee_abstain,
            r.after_clarify_correct, r.after_clarify_wrong, r.after_clarify_abstain,
            comma
        ));
    }
    json.push_str("    ]\n  }\n");
    json.push_str("}\n");

    let out_json = out_dir.join("resultados_v07.json");
    fs::write(&out_json, &json).map_err(|e| e.to_string())?;
    println!("\nSaved full benchmark results to {}", out_json.display());
    Ok(())
}
