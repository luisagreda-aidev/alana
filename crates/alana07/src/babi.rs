//! Unified English bAbI QA1 / QA2 / QA3 benchmark on ALANA 0.7's bounded Rust engine
//! with indexed consequence-driven predicate induction (ZERO supporting-sentence labels)
//! and 13-predicate one-by-one Active Doubt recovery benchmark.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use crate::hash_sha::FastMap;
use crate::state::{
    norm_key, CommitteeDecision, CommitteeState, Event, Query, QueryKind, RelType, WorldOp,
    WorldState, CORE_BABI_OPS,
};

#[derive(Clone, Debug)]
pub enum BabiStep {
    Fact {
        predicate: String,
        arg1: String,
        arg2: String,
    },
    Ask {
        entity: String,
        before_loc: Option<String>,
        answer: String,
    },
}

pub type BabiEpisode = Vec<BabiStep>;

pub fn load_babi_file(path: &Path) -> Result<Vec<BabiEpisode>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Failed reading {}: {}", path.display(), e))?;
    let mut episodes: Vec<BabiEpisode> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (idx_str, body) = line
            .split_once(' ')
            .ok_or_else(|| format!("Malformed bAbI line: {}", line))?;
        if idx_str == "1" {
            episodes.push(Vec::new());
        }
        let ep = episodes.last_mut().ok_or("Missing episode start")?;
        if let Some((q_part, rest)) = body.split_once('\t') {
            // Strictly ignore supporting-fact IDs after second tab!
            let ans = rest.split('\t').next().unwrap_or("").trim().to_string();
            let cleaned = q_part.trim().trim_end_matches('?');
            let ws: Vec<&str> = cleaned.split_whitespace().collect();
            if let Some(pos) = ws.iter().position(|&w| w == "before") {
                let entity = ws[pos - 1].to_string();
                let before_loc = ws[ws.len() - 1].to_string();
                ep.push(BabiStep::Ask {
                    entity,
                    before_loc: Some(before_loc),
                    answer: ans,
                });
            } else {
                let entity = ws[ws.len() - 1].to_string();
                ep.push(BabiStep::Ask {
                    entity,
                    before_loc: None,
                    answer: ans,
                });
            }
        } else {
            let cleaned = body.trim().trim_end_matches('.');
            let cleaned = cleaned.strip_suffix(" there").unwrap_or(cleaned);
            let ws: Vec<&str> = cleaned.split_whitespace().collect();
            if ws.len() >= 3 {
                let arg1 = ws[0].to_string();
                let arg2 = ws[ws.len() - 1].to_string();
                let pred = ws[1..ws.len() - 1].join(" ");
                ep.push(BabiStep::Fact {
                    predicate: pred,
                    arg1,
                    arg2,
                });
            }
        }
    }
    Ok(episodes)
}

#[derive(Clone, Debug, Default)]
pub struct BabiEvalStats {
    pub total: usize,
    pub correct: usize,
    pub wrong: usize,
    pub abstain: usize,
    pub max_turn_ops: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BabiMode {
    FullState,
    LastMentioned,
    NoFollow,
    OnlyNow,
}

pub fn eval_babi_episodes(
    episodes: &[BabiEpisode],
    rules: &FastMap<String, WorldOp>,
    locations: &BTreeSet<String>,
    mode: BabiMode,
    outputs: Option<&mut Vec<Option<String>>>,
) -> BabiEvalStats {
    let mut stats = BabiEvalStats::default();
    let mut out_opt = outputs;
    for ep in episodes {
        let mut world = WorldState::new();
        let mut last_loc: Option<String> = None;
        let mut turn = 0u32;
        for step in ep {
            match step {
                BabiStep::Fact { predicate, arg1, arg2 } => {
                    turn += 1;
                    if locations.contains(arg2) {
                        last_loc = Some(arg2.clone());
                    }
                    if let Some(&op) = rules.get(predicate) {
                        let actual_op = if mode == BabiMode::NoFollow && op == WorldOp::PickUp {
                            // Snapshot location on pickup without attaching follower!
                            let mut w_ev = Event::simple(turn, turn, WorldOp::PickUp, arg1, arg2, RelType::Owner);
                            world.apply(&w_ev);
                            w_ev.op = WorldOp::DropFreeze;
                            world.apply(&w_ev);
                            continue;
                        } else {
                            op
                        };
                        let rel = match actual_op {
                            WorldOp::MoveFollow => RelType::Location,
                            _ => RelType::Owner,
                        };
                        world.apply(&Event::simple(turn, turn, actual_op, arg1, arg2, rel));
                    }
                }
                BabiStep::Ask { entity, before_loc, answer } => {
                    let guess = if mode == BabiMode::LastMentioned {
                        last_loc.clone()
                    } else {
                        let kind = match (before_loc, mode == BabiMode::OnlyNow) {
                            (Some(loc), false) => QueryKind::Before(loc.clone()),
                            _ => QueryKind::Now,
                        };
                        world
                            .query(&Query {
                                entity: entity.clone(),
                                rel_type: RelType::Location,
                                kind,
                            })
                            .value
                    };
                    if let Some(ref mut vec) = out_opt {
                        vec.push(guess.clone());
                    }
                    stats.total += 1;
                    match guess {
                        None => stats.abstain += 1,
                        Some(g) if norm_key(&g) == norm_key(answer) => stats.correct += 1,
                        Some(_) => stats.wrong += 1,
                    }
                }
            }
        }
        if world.metrics.max_ops_single_turn > stats.max_turn_ops {
            stats.max_turn_ops = world.metrics.max_ops_single_turn;
        }
    }
    stats
}

#[derive(Clone, Debug)]
pub struct InductionReport {
    pub rules: FastMap<String, WorldOp>,
    pub indexed_ep_evals: usize,
    pub naive_ep_evals: usize,
    pub train_correct: usize,
    pub train_total: usize,
}

/// Scalable indexed consequence-driven predicate induction (addresses O(N^2) rescan bottleneck).
/// Uses ONLY Q&A consequences from `train_eps` — ZERO supporting-sentence IDs!
pub fn induce_babi_rules_indexed(train_eps: &[BabiEpisode], max_eps_per_pred: usize) -> InductionReport {
    let mut pred_set: BTreeSet<String> = BTreeSet::new();
    let mut pred_to_eps: FastMap<String, Vec<usize>> = FastMap::default();
    for (ei, ep) in train_eps.iter().enumerate() {
        let mut seen_in_ep: BTreeSet<&str> = BTreeSet::new();
        for step in ep {
            if let BabiStep::Fact { predicate, .. } = step {
                pred_set.insert(predicate.clone());
                if seen_in_ep.insert(predicate.as_str()) {
                    let v = pred_to_eps.entry(predicate.clone()).or_default();
                    if v.len() < max_eps_per_pred {
                        v.push(ei);
                    }
                }
            }
        }
    }
    let preds: Vec<String> = pred_set.into_iter().collect();
    let mut rules: FastMap<String, WorldOp> = FastMap::default();
    for p in &preds {
        rules.insert(p.clone(), WorldOp::Skip);
    }

    let empty_locs = BTreeSet::new();
    let mut indexed_ep_evals = 0usize;
    let sweeps = 3usize;
    let naive_ep_evals = sweeps * preds.len() * CORE_BABI_OPS.len() * train_eps.len();

    for _ in 0..sweeps {
        for p in &preds {
            let cur = rules[p];
            let mut choices = vec![cur];
            for &op in &CORE_BABI_OPS {
                if op != cur {
                    choices.push(op);
                }
            }
            let ep_ids = &pred_to_eps[p];
            let subset: Vec<BabiEpisode> = ep_ids.iter().map(|&i| train_eps[i].clone()).collect();
            let mut best_op = cur;
            let mut best_score = 0usize;
            for (ci, &op) in choices.iter().enumerate() {
                rules.insert(p.clone(), op);
                let st = eval_babi_episodes(&subset, &rules, &empty_locs, BabiMode::FullState, None);
                indexed_ep_evals += subset.len();
                if ci == 0 || st.correct > best_score {
                    best_score = st.correct;
                    best_op = op;
                }
            }
            rules.insert(p.clone(), best_op);
        }
    }

    let full = eval_babi_episodes(train_eps, &rules, &empty_locs, BabiMode::FullState, None);
    InductionReport {
        rules,
        indexed_ep_evals,
        naive_ep_evals,
        train_correct: full.correct,
        train_total: full.total,
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct BabiActiveDoubtRow {
    pub hidden_predicate: String,
    pub learned_op: WorldOp,
    pub turns_to_learn: usize,
    pub surviving_ops: Vec<WorldOp>,
    pub ignore_correct: usize,
    pub ignore_wrong: usize,
    pub ignore_abstain: usize,
    pub blanket_correct: usize,
    pub blanket_wrong: usize,
    pub blanket_abstain: usize,
    pub committee_correct: usize,
    pub committee_wrong: usize,
    pub committee_abstain: usize,
    pub after_clarify_correct: usize,
    pub after_clarify_wrong: usize,
    pub after_clarify_abstain: usize,
}

/// Evaluate hiding a single predicate across QA1+QA2+QA3 test (3,000 queries) and active 1-2 turn recovery.
pub fn run_babi_active_doubt_one(
    train_eps: &[BabiEpisode],
    test_eps: &[BabiEpisode],
    full_rules: &FastMap<String, WorldOp>,
    hidden_pred: &str,
) -> BabiActiveDoubtRow {
    let mut partial_rules = full_rules.clone();
    partial_rules.remove(hidden_pred);

    // 1) Active clarification on training episodes: find minimal splitting queries to identify `hidden_pred`!
    let mut live_ops: Vec<WorldOp> = CORE_BABI_OPS.to_vec();
    let mut turns_to_learn = 0usize;
    'outer: for ep in train_eps {
        let mut comm = CommitteeState::new();
        let mut turn = 0u32;
        for step in ep {
            match step {
                BabiStep::Fact { predicate, arg1, arg2 } => {
                    turn += 1;
                    if predicate == hidden_pred {
                        comm.step_unseen_predicate(
                            hidden_pred,
                            &Event::simple(turn, turn, WorldOp::Skip, arg1, arg2, RelType::Location),
                            &live_ops,
                        );
                    } else if let Some(&op) = partial_rules.get(predicate) {
                        let rel = if op == WorldOp::MoveFollow { RelType::Location } else { RelType::Owner };
                        comm.step_known(&Event::simple(turn, turn, op, arg1, arg2, rel));
                    }
                }
                BabiStep::Ask { entity, before_loc, answer } => {
                    let q = Query {
                        entity: entity.clone(),
                        rel_type: RelType::Location,
                        kind: match before_loc {
                            Some(loc) => QueryKind::Before(loc.clone()),
                            None => QueryKind::Now,
                        },
                    };
                    if let CommitteeDecision::Abstain { .. } = comm.query_committee(&q) {
                        turns_to_learn += 1;
                        comm.revise_from_answer(&q, Some(answer.as_str()));
                        let surv = comm.surviving_ops_for(hidden_pred);
                        if !surv.is_empty() {
                            live_ops = surv;
                        }
                        if live_ops.len() <= 1 {
                            break 'outer;
                        }
                    }
                }
            }
        }
    }

    // Helper to score test episodes under four policies:
    // (a) ignore unknown (skip), (b) blanket abstain once unknown seen, (c) unanimous committee over CORE_BABI_OPS, (d) committee over learned `live_ops`.
    let mut ig = (0usize, 0usize, 0usize);
    let mut bl = (0usize, 0usize, 0usize);
    let mut cm = (0usize, 0usize, 0usize);
    let mut af = (0usize, 0usize, 0usize);

    for ep in test_eps {
        let mut w_ig = WorldState::new();
        let mut seen_unknown = false;
        let mut comm_full = CommitteeState::new();
        let mut comm_after = CommitteeState::new();
        let mut turn = 0u32;

        for step in ep {
            match step {
                BabiStep::Fact { predicate, arg1, arg2 } => {
                    turn += 1;
                    if predicate == hidden_pred {
                        seen_unknown = true;
                        let tmpl = Event::simple(turn, turn, WorldOp::Skip, arg1, arg2, RelType::Location);
                        comm_full.step_unseen_predicate(hidden_pred, &tmpl, &CORE_BABI_OPS);
                        comm_after.step_unseen_predicate(hidden_pred, &tmpl, &live_ops);
                    } else if let Some(&op) = partial_rules.get(predicate) {
                        let rel = if op == WorldOp::MoveFollow { RelType::Location } else { RelType::Owner };
                        let ev = Event::simple(turn, turn, op, arg1, arg2, rel);
                        w_ig.apply(&ev);
                        comm_full.step_known(&ev);
                        comm_after.step_known(&ev);
                    }
                }
                BabiStep::Ask { entity, before_loc, answer } => {
                    let q = Query {
                        entity: entity.clone(),
                        rel_type: RelType::Location,
                        kind: match before_loc {
                            Some(loc) => QueryKind::Before(loc.clone()),
                            None => QueryKind::Now,
                        },
                    };
                    let ans_n = norm_key(answer);
                    // (a) Ignore
                    match w_ig.query(&q).norm_value {
                        None => ig.2 += 1,
                        Some(v) if v == ans_n => ig.0 += 1,
                        Some(_) => ig.1 += 1,
                    }
                    // (b) Blanket abstain
                    if seen_unknown {
                        bl.2 += 1;
                    } else {
                        match w_ig.query(&q).norm_value {
                            None => bl.2 += 1,
                            Some(v) if v == ans_n => bl.0 += 1,
                            Some(_) => bl.1 += 1,
                        }
                    }
                    // (c) Unanimous Committee (before clarification)
                    match comm_full.query_committee(&q) {
                        CommitteeDecision::Answer(a) if a.norm_value.as_deref() == Some(ans_n.as_str()) => cm.0 += 1,
                        CommitteeDecision::Answer(_) => cm.1 += 1,
                        CommitteeDecision::Unanswerable | CommitteeDecision::Abstain { .. } => cm.2 += 1,
                    }
                    // (d) After 1-2 turn active clarification
                    match comm_after.query_committee(&q) {
                        CommitteeDecision::Answer(a) if a.norm_value.as_deref() == Some(ans_n.as_str()) => af.0 += 1,
                        CommitteeDecision::Answer(_) => af.1 += 1,
                        CommitteeDecision::Unanswerable | CommitteeDecision::Abstain { .. } => af.2 += 1,
                    }
                }
            }
        }
    }

    BabiActiveDoubtRow {
        hidden_predicate: hidden_pred.to_string(),
        learned_op: full_rules[hidden_pred],
        turns_to_learn,
        surviving_ops: live_ops,
        ignore_correct: ig.0,
        ignore_wrong: ig.1,
        ignore_abstain: ig.2,
        blanket_correct: bl.0,
        blanket_wrong: bl.1,
        blanket_abstain: bl.2,
        committee_correct: cm.0,
        committee_wrong: cm.1,
        committee_abstain: cm.2,
        after_clarify_correct: af.0,
        after_clarify_wrong: af.1,
        after_clarify_abstain: af.2,
    }
}
