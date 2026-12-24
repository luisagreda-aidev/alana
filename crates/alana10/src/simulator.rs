//! Module 2 — Bounded Multi-Step Non-Mutating Counterfactual Simulator (`0 FLOPs`, depth <= 4, O(1)).
//!
//! Clones ONLY the bounded affected entities via `WorldState10::extract_bounded_slice`, runs 1..=4
//! hypothetical actions on the local slice while taking `&WorldState10` immutably (compile-time
//! guarantee of zero real-world mutation!), and produces grounded Spanish explanations with
//! exact remainder/deficit and provenance turn citations.

use crate::algebra::{
    norm_key, ActionFrame, AttrId, ContradictionAlert, ContradictionKind, MicroProgram, RelId,
    StepOutcome, WorldState10, MAX_SIM_DEPTH,
};

#[derive(Clone, Debug)]
pub struct SimStep {
    pub prog: MicroProgram,
    pub frame: ActionFrame,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimulationResult {
    pub feasible: bool,
    pub steps_executed: usize,
    pub failed_step: Option<usize>,
    pub target_actor: String,
    pub target_attr: Option<AttrId>,
    pub pre_value: Option<i64>,
    pub post_value: Option<i64>,
    /// Positive or zero when feasible (remainder after last action); negative when infeasible (-deficit).
    pub signed_margin: Option<i64>,
    pub failure: Option<ContradictionAlert>,
    pub source_turns: Vec<u32>,
    pub explanation: String,
}

/// Complete missing seller slot on a feasibility purchase frame using the current simulated world's
/// `Owner(item1)` if `actor2` was omitted in a natural question (e.g., "¿Le alcanza a Luis para comprar el libro por 15 euros?").
fn enrich_frame_from_world(sim_world: &WorldState10, frame: &ActionFrame) -> ActionFrame {
    let mut out = frame.clone();
    if out.actor2.is_none() {
        if let Some(ref item) = out.item1 {
            if let Some(owner_rec) = sim_world.get_rel_now(&norm_key(item), RelId::Owner) {
                out.actor2 = Some(owner_rec.value.clone());
            }
        }
    }
    out
}

fn format_turns_cite(turns: &[u32], steps: usize) -> String {
    if steps >= 2 {
        return format!("[simulación {} pasos]", steps);
    }
    if turns.is_empty() {
        return "[fuente: estado actual]".to_string();
    }
    if turns.len() == 1 {
        return format!("[fuente: turno #{}]", turns[0]);
    }
    let parts: Vec<String> = turns.iter().map(|t| format!("#{}", t)).collect();
    format!("[fuente: turnos {}]", parts.join(", "))
}

/// Pure non-mutating counterfactual rollout (`depth <= MAX_SIM_DEPTH = 4`, strictly O(1)).
/// Takes `&WorldState10` by shared immutable reference — real world state CANNOT be mutated!
pub fn simulate_plan(
    real_world: &WorldState10,
    steps: &[SimStep],
    focus_actor: Option<&str>,
    focus_attr: Option<AttrId>,
) -> SimulationResult {
    let capped_len = steps.len().min(MAX_SIM_DEPTH);
    let mut seeds: Vec<String> = Vec::with_capacity(24);
    for st in steps.iter().take(capped_len) {
        for n in st.frame.all_entity_norms() {
            if !seeds.contains(&n) {
                seeds.push(n);
            }
        }
    }
    if let Some(fa) = focus_actor {
        let fnm = norm_key(fa);
        if !fnm.is_empty() && !seeds.contains(&fnm) {
            seeds.push(fnm);
        }
    }

    // Strictly O(1) bounded local slice!
    let mut sim_world = real_world.extract_bounded_slice(&seeds);

    let last_frame = steps.get(capped_len.saturating_sub(1)).map(|s| &s.frame);
    let actor_display = focus_actor
        .map(|s| s.to_string())
        .or_else(|| last_frame.and_then(|f| f.actor1.clone()))
        .unwrap_or_default();
    let actor_norm = norm_key(&actor_display);

    let inferred_attr = focus_attr.or_else(|| {
        for st in steps.iter().take(capped_len).rev() {
            for op in &st.prog.ops {
                match *op {
                    crate::algebra::MicroOp::AddInt(_, a, _) => return Some(a),
                    crate::algebra::MicroOp::Guard(crate::algebra::Cond::Single(
                        crate::algebra::SimpleCond::IntGe(_, a),
                    )) => return Some(a),
                    crate::algebra::MicroOp::Guard(crate::algebra::Cond::Both(
                        crate::algebra::SimpleCond::IntGe(_, a),
                        _,
                    )) => return Some(a),
                    _ => {}
                }
            }
        }
        None
    });

    let mut source_turns: Vec<u32> = Vec::new();
    if let Some(attr) = inferred_attr {
        for t in real_world.int_history_turns(&actor_norm, attr) {
            if !source_turns.contains(&t) {
                source_turns.push(t);
            }
        }
    }
    if let Some(lf) = last_frame {
        if let Some(ref item) = lf.item1 {
            if let Some(orec) = real_world.get_rel_now(&norm_key(item), RelId::Owner) {
                if !source_turns.contains(&orec.turn_id) {
                    source_turns.push(orec.turn_id);
                }
            }
        }
    }
    source_turns.sort_unstable();

    let pre_val = inferred_attr.map(|a| sim_world.get_int(&actor_norm, a));
    let mut pre_last_step_val = pre_val;

    for (idx, st) in steps.iter().take(capped_len).enumerate() {
        if idx + 1 == capped_len {
            pre_last_step_val = inferred_attr.map(|a| sim_world.get_int(&actor_norm, a));
        }
        let enriched = enrich_frame_from_world(&sim_world, &st.frame);
        match sim_world.execute_program(&st.prog, &enriched) {
            StepOutcome::Committed => {}
            StepOutcome::Rejected(alert) => {
                let signed_margin = match (alert.available_int, alert.needed_int) {
                    (Some(avail), Some(need)) => Some(avail - need),
                    _ => None,
                };
                let cite = format_turns_cite(&source_turns, capped_len);
                let explanation = match alert.kind {
                    ContradictionKind::InsufficientFunds | ContradictionKind::InsufficientStock => {
                        let attr = inferred_attr.unwrap_or(AttrId::Saldo);
                        let avail = alert.available_int.unwrap_or(0);
                        let need = alert.needed_int.unwrap_or(0);
                        let deficit = need - avail;
                        let unit = if deficit == 1 {
                            attr.unit_singular()
                        } else {
                            attr.unit_plural()
                        };
                        if capped_len >= 2 && idx == 0 {
                            format!(
                                "No: falla el paso 1 ({} tiene {} {} y faltan {} {}) {}.",
                                alert.subject,
                                avail,
                                attr.unit_plural(),
                                deficit,
                                unit,
                                cite
                            )
                        } else if capped_len >= 2 {
                            format!(
                                "No: tras el paso previo {} tendría {} {} y le faltarían {} {} {}.",
                                alert.subject,
                                avail,
                                attr.unit_plural(),
                                deficit,
                                unit,
                                cite
                            )
                        } else {
                            format!(
                                "No: {} tiene {} {} y faltan {} {} {}.",
                                alert.subject,
                                avail,
                                attr.unit_plural(),
                                deficit,
                                unit,
                                cite
                            )
                        }
                    }
                    ContradictionKind::OwnershipMismatch | ContradictionKind::HolderMismatch => {
                        format!(
                            "No: '{}' pertenece actualmente a '{}', no a '{}' {}.",
                            alert.subject, alert.observed, alert.expected, cite
                        )
                    }
                    ContradictionKind::LocationConflict | ContradictionKind::MissingSlot => {
                        format!("No: {} {}.", alert.message, cite)
                    }
                };
                return SimulationResult {
                    feasible: false,
                    steps_executed: idx + 1,
                    failed_step: Some(idx + 1),
                    target_actor: actor_display,
                    target_attr: inferred_attr,
                    pre_value: pre_last_step_val,
                    post_value: pre_last_step_val,
                    signed_margin,
                    failure: Some(alert),
                    source_turns,
                    explanation,
                };
            }
        }
    }

    let post_val = inferred_attr.map(|a| sim_world.get_int(&actor_norm, a));
    let cite = format_turns_cite(&source_turns, capped_len);
    let explanation = if let (Some(attr), Some(post)) = (inferred_attr, post_val) {
        let pre_last = pre_last_step_val.unwrap_or(post);
        if capped_len >= 2 {
            let delta_step1 = steps
                .first()
                .and_then(|s| s.frame.amount)
                .unwrap_or(pre_last - pre_val.unwrap_or(0));
            format!(
                "Sí: tras recibir {} {} {} tendría {} {} y le sobrarían {} {} {}.",
                delta_step1,
                attr.unit_plural(),
                actor_display,
                pre_last,
                attr.unit_plural(),
                post,
                attr.unit_plural(),
                cite
            )
        } else {
            format!(
                "Sí: {} tiene {} {} y le sobrarían {} {} {}.",
                actor_display,
                pre_last,
                attr.unit_plural(),
                post,
                attr.unit_plural(),
                cite
            )
        }
    } else {
        format!("Sí: la operación es factible {}.", cite)
    };

    SimulationResult {
        feasible: true,
        steps_executed: capped_len,
        failed_step: None,
        target_actor: actor_display,
        target_attr: inferred_attr,
        pre_value: pre_last_step_val,
        post_value: post_val,
        signed_margin: post_val,
        failure: None,
        source_turns,
        explanation,
    }
}

/// Convenience helper checking whether a `SimulationResult` did not mutate the real world state.
pub fn assert_world_unchanged(before: &WorldState10, after: &WorldState10) -> bool {
    before.rels == after.rels
        && before.ints == after.ints
        && before.links == after.links
        && before.carried_by == after.carried_by
        && before.contradictions == after.contradictions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{Cond, DeltaExpr, MicroOp, SimpleCond, Slot, SlotRef};

    #[test]
    fn test_feasibility_and_two_step_what_if_non_mutating() {
        let mut w = WorldState10::new();
        let add_saldo = MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Saldo,
            DeltaExpr::PosAmount,
        )]);
        let set_owner = MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]);
        let transfer_money = MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo))),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::PosAmount),
        ]);
        let buy = MicroProgram::new(vec![
            MicroOp::Guard(Cond::Both(
                SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo),
                SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor2),
            )),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::PosAmount),
        ]);

        // Luis has 12 euros, Ana has 30 euros and owns libro
        w.execute_program(
            &add_saldo,
            &ActionFrame {
                turn_id: 1, pred_verb: "tiene".into(), unit_word: Some("euros".into()),
                actor1: Some("Luis".into()), actor2: None, item1: None, item2: None,
                location: None, amount: Some(12), has_neg: false,
            },
        );
        w.execute_program(
            &add_saldo,
            &ActionFrame {
                turn_id: 2, pred_verb: "tiene".into(), unit_word: Some("euros".into()),
                actor1: Some("Ana".into()), actor2: None, item1: None, item2: None,
                location: None, amount: Some(30), has_neg: false,
            },
        );
        w.execute_program(
            &set_owner,
            &ActionFrame {
                turn_id: 3, pred_verb: "tiene".into(), unit_word: None,
                actor1: Some("Ana".into()), actor2: None, item1: Some("libro".into()),
                item2: None, location: None, amount: None, has_neg: false,
            },
        );

        let snap = w.clone();

        // 1-step feasibility: Can Luis buy libro for 15 euros? -> No, deficit 3!
        let buy_frame = ActionFrame {
            turn_id: 99, pred_verb: "comprar".into(), unit_word: Some("euros".into()),
            actor1: Some("Luis".into()), actor2: None, item1: Some("libro".into()),
            item2: None, location: None, amount: Some(15), has_neg: false,
        };
        let r1 = simulate_plan(
            &w,
            &[SimStep { prog: buy.clone(), frame: buy_frame.clone() }],
            Some("Luis"),
            Some(AttrId::Saldo),
        );
        assert!(!r1.feasible);
        assert_eq!(r1.signed_margin, Some(-3));
        assert!(r1.explanation.contains("12 euros"));
        assert!(r1.explanation.contains("faltan 3 euros"));
        assert!(assert_world_unchanged(&snap, &w));

        // 2-step what-if: If Ana transfers 5 euros to Luis, can Luis buy libro for 15 euros? -> Yes, remainder 2!
        let xfer_frame = ActionFrame {
            turn_id: 98, pred_verb: "transfiere".into(), unit_word: Some("euros".into()),
            actor1: Some("Ana".into()), actor2: Some("Luis".into()), item1: None,
            item2: None, location: None, amount: Some(5), has_neg: false,
        };
        let r2 = simulate_plan(
            &w,
            &[
                SimStep { prog: transfer_money, frame: xfer_frame },
                SimStep { prog: buy, frame: buy_frame },
            ],
            Some("Luis"),
            Some(AttrId::Saldo),
        );
        assert!(r2.feasible);
        assert_eq!(r2.pre_value, Some(17));
        assert_eq!(r2.post_value, Some(2));
        assert_eq!(r2.signed_margin, Some(2));
        assert!(r2.explanation.contains("17 euros"));
        assert!(r2.explanation.contains("sobrarían 2 euros"));
        assert!(r2.explanation.contains("[simulación 2 pasos]"));
        assert!(assert_world_unchanged(&snap, &w));
    }
}
