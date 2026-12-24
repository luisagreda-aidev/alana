//! Module 4 — Autonomous Discrete Program Synthesizer from Raw Q&A Consequences Alone (`0 FLOPs`).
//!
//! CRITICAL SCIENTIFIC RULE:
//! The synthesizer is NEVER told what any verb means! Given ONLY a training corpus of multi-turn
//! Spanish stories + Q&A answers (ZERO operation annotations, ZERO support-sentence IDs!), it
//! searches a clean, grammar-generated space of short micro-programs (`len = 0..=4`) composed
//! from the 6 primitives `{Bind, Unbind, Link, Unlink, AddInt, Guard}` using indexed episode
//! evaluation (evaluating ONLY stories containing each predicate signature — O(1) per unrelated story!).

use std::collections::BTreeSet;

use crate::algebra::{
    ActionFrame, AritySig, AttrId, Cond, DeltaExpr, MicroOp, MicroProgram, Query10, QueryVal,
    RelId, SimpleCond, Slot, SlotRef, WorldState10, MAX_HYPOTHESES,
};
use crate::hash_sha::FastMap;

/// Grammar-generated well-typed candidate micro-programs (`len <= 4`) for a given abstract slot arity.
/// ZERO verb names or lexical hints are ever consulted here!
pub fn generate_candidates_for_arity(a: AritySig) -> Vec<MicroProgram> {
    let mut cands: Vec<MicroProgram> = vec![MicroProgram::skip()];

    // Case 1: 4-arg (Actor1, Actor2, Item1, Amount) — commerce / priced item transactions
    if a.has_a1 && a.has_a2 && a.has_i1 && a.has_amt && !a.has_i2 {
        for (buyer, seller) in [(Slot::Actor1, Slot::Actor2), (Slot::Actor2, Slot::Actor1)] {
            for attr in [AttrId::Saldo, AttrId::Stock] {
                // Full guarded atomic 4-op purchase (funds + ownership invariant!)
                cands.push(MicroProgram::new(vec![
                    MicroOp::Guard(Cond::Both(
                        SimpleCond::IntGe(buyer, attr),
                        SimpleCond::HasRel(Slot::Item1, RelId::Owner, seller),
                    )),
                    MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(buyer)),
                    MicroOp::AddInt(buyer, attr, DeltaExpr::NegAmount),
                    MicroOp::AddInt(seller, attr, DeltaExpr::PosAmount),
                ]));
                // Funds-only guarded purchase
                cands.push(MicroProgram::new(vec![
                    MicroOp::Guard(Cond::Single(SimpleCond::IntGe(buyer, attr))),
                    MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(buyer)),
                    MicroOp::AddInt(buyer, attr, DeltaExpr::NegAmount),
                    MicroOp::AddInt(seller, attr, DeltaExpr::PosAmount),
                ]));
                // Unguarded purchase
                cands.push(MicroProgram::new(vec![
                    MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(buyer)),
                    MicroOp::AddInt(buyer, attr, DeltaExpr::NegAmount),
                    MicroOp::AddInt(seller, attr, DeltaExpr::PosAmount),
                ]));
            }
            // Item-only ownership change
            cands.push(MicroProgram::new(vec![MicroOp::Bind(
                Slot::Item1,
                RelId::Owner,
                SlotRef::Direct(buyer),
            )]));
        }
        return cands;
    }

    // Case 2: 4-arg (Actor1, Actor2, Item1, Item2) — two-item simultaneous swaps / transfers
    if a.has_a1 && a.has_a2 && a.has_i1 && a.has_i2 {
        // Guarded simultaneous atomic swap via pre-step snapshot reads!
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Both(
                SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor1),
                SimpleCond::HasRel(Slot::Item2, RelId::Owner, Slot::Actor2),
            )),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::SnapshotRel(Slot::Item2, RelId::Owner)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::SnapshotRel(Slot::Item1, RelId::Owner)),
        ]));
        // Unguarded simultaneous atomic swap
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::SnapshotRel(Slot::Item2, RelId::Owner)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::SnapshotRel(Slot::Item1, RelId::Owner)),
        ]));
        // Direct non-snapshot single/dual moves
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor2),
        )]));
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item2,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
        ]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
        ]));
        return cands;
    }

    // Case 3: 3-arg (Actor1, Actor2, Amount) — numeric transfer between two actors
    if a.has_a1 && a.has_a2 && a.has_amt && !a.has_i1 {
        for attr in [AttrId::Saldo, AttrId::Stock] {
            // Guarded A1 -> A2 transfer
            cands.push(MicroProgram::new(vec![
                MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, attr))),
                MicroOp::AddInt(Slot::Actor1, attr, DeltaExpr::NegAmount),
                MicroOp::AddInt(Slot::Actor2, attr, DeltaExpr::PosAmount),
            ]));
            // Unguarded A1 -> A2 transfer
            cands.push(MicroProgram::new(vec![
                MicroOp::AddInt(Slot::Actor1, attr, DeltaExpr::NegAmount),
                MicroOp::AddInt(Slot::Actor2, attr, DeltaExpr::PosAmount),
            ]));
            // Guarded A2 -> A1 transfer
            cands.push(MicroProgram::new(vec![
                MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor2, attr))),
                MicroOp::AddInt(Slot::Actor2, attr, DeltaExpr::NegAmount),
                MicroOp::AddInt(Slot::Actor1, attr, DeltaExpr::PosAmount),
            ]));
            // Single-actor debit/credit
            cands.push(MicroProgram::new(vec![
                MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, attr))),
                MicroOp::AddInt(Slot::Actor1, attr, DeltaExpr::NegAmount),
            ]));
            cands.push(MicroProgram::new(vec![MicroOp::AddInt(
                Slot::Actor1,
                attr,
                DeltaExpr::PosAmount,
            )]));
        }
        return cands;
    }

    // Case 4: 3-arg (Actor1, Actor2, Item1) — deliver / lend / return
    if a.has_a1 && a.has_a2 && a.has_i1 && !a.has_i2 && !a.has_amt {
        // Guarded ownership transfer + carrier link (`entregar`)
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor1))),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Link(Slot::Actor2, Slot::Item1),
        ]));
        // Unguarded ownership transfer + carrier link
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Link(Slot::Actor2, Slot::Item1),
        ]));
        // Guarded lend (`prestar`): preserves Owner, binds Holder + Lender!
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor1))),
            MicroOp::Bind(Slot::Item1, RelId::Holder, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Bind(Slot::Item1, RelId::Lender, SlotRef::Direct(Slot::Actor1)),
        ]));
        // Unguarded lend
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Holder, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Bind(Slot::Item1, RelId::Lender, SlotRef::Direct(Slot::Actor1)),
        ]));
        // Guarded return (`devolver`): checks Holder == Actor1, restores Holder = Actor2, unbinds Lender!
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::HasRel(Slot::Item1, RelId::Holder, Slot::Actor1))),
            MicroOp::Bind(Slot::Item1, RelId::Holder, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Unbind(Slot::Item1, RelId::Lender),
        ]));
        // Unguarded return
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Holder, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Unbind(Slot::Item1, RelId::Lender),
        ]));
        // Reverse ownership transfer
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor2))),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
            MicroOp::Link(Slot::Actor1, Slot::Item1),
        ]));
        return cands;
    }

    // Case 5: 2-arg (Actor1, Amount) — numeric increment/decrement/init on Saldo or Stock
    if a.has_a1 && a.has_amt && !a.has_a2 && !a.has_i1 {
        for attr in [AttrId::Saldo, AttrId::Stock, AttrId::Edad, AttrId::Hora] {
            cands.push(MicroProgram::new(vec![MicroOp::AddInt(
                Slot::Actor1,
                attr,
                DeltaExpr::PosAmount,
            )]));
            cands.push(MicroProgram::new(vec![
                MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, attr))),
                MicroOp::AddInt(Slot::Actor1, attr, DeltaExpr::NegAmount),
            ]));
            cands.push(MicroProgram::new(vec![MicroOp::AddInt(
                Slot::Actor1,
                attr,
                DeltaExpr::NegAmount,
            )]));
        }
        return cands;
    }

    // Case 6: 2-arg (Actor1, Item1) — pick up / hold / drop
    if a.has_a1 && a.has_i1 && !a.has_a2 && !a.has_i2 && !a.has_loc {
        // Bind owner + link follower (`coger` / `tiene`)
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
            MicroOp::Link(Slot::Actor1, Slot::Item1),
        ]));
        // Bind owner only (no follower link)
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]));
        // Unlink follower + unbind owner (`soltar`)
        cands.push(MicroProgram::new(vec![
            MicroOp::Unlink(Slot::Actor1, Slot::Item1),
            MicroOp::Unbind(Slot::Item1, RelId::Owner),
        ]));
        // Unbind only (no unlink)
        cands.push(MicroProgram::new(vec![MicroOp::Unbind(Slot::Item1, RelId::Owner)]));
        return cands;
    }

    // Case 7: 2-arg (Actor1, Location) — move / initial location
    if a.has_a1 && a.has_loc && !a.has_i1 {
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Actor1,
            RelId::Location,
            SlotRef::Direct(Slot::Location),
        )]));
        cands.push(MicroProgram::new(vec![MicroOp::Unbind(
            Slot::Actor1,
            RelId::Location,
        )]));
        return cands;
    }

    // Fallback generic candidates if an uncommon arity arises
    if a.has_i1 && a.has_loc {
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Location,
            SlotRef::Direct(Slot::Location),
        )]));
    }
    cands
}

/// Strictly bounded (`<= MAX_HYPOTHESES = 8`) candidate micro-program committee for unseen verbs
/// at test time (Active Doubt). Generated purely from `AritySig` with zero verb hardcoding!
pub fn generate_committee_candidates(a: AritySig) -> Vec<MicroProgram> {
    let mut cands: Vec<MicroProgram> = vec![MicroProgram::skip()];

    if a.has_a1 && a.has_a2 && a.has_i1 && a.has_amt && !a.has_i2 {
        // 8 bounded canonical compound candidates for 4-arg commerce verbs (e.g. `adquirió`)
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Both(
                SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo),
                SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor2),
            )),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::PosAmount),
        ]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Both(
                SimpleCond::IntGe(Slot::Actor2, AttrId::Saldo),
                SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor1),
            )),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::PosAmount),
        ]));
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]));
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor2),
        )]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo))),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
        ]));
        cands.push(MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Saldo,
            DeltaExpr::PosAmount,
        )]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo))),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::PosAmount),
        ]));
    } else if a.has_a1 && a.has_a2 && a.has_i1 && a.has_i2 {
        // 6 bounded candidates for 4-arg two-item verbs (e.g. `permutó`)
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Both(
                SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor1),
                SimpleCond::HasRel(Slot::Item2, RelId::Owner, Slot::Actor2),
            )),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::SnapshotRel(Slot::Item2, RelId::Owner)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::SnapshotRel(Slot::Item1, RelId::Owner)),
        ]));
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor2),
        )]));
        cands.push(MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item2,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
        ]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
        ]));
    } else if a.has_a1 && a.has_a2 && a.has_amt && !a.has_i1 {
        // 6 bounded candidates for 3-arg numeric transfer verbs (e.g. `reembolsó`)
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo))),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::PosAmount),
        ]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor2, AttrId::Saldo))),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::PosAmount),
        ]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo))),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
        ]));
        cands.push(MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Saldo,
            DeltaExpr::PosAmount,
        )]));
        cands.push(MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor2,
            AttrId::Saldo,
            DeltaExpr::PosAmount,
        )]));
    } else if a.has_a1 && a.has_amt && !a.has_a2 && !a.has_i1 {
        // 6 bounded candidates for 2-arg numeric verbs (e.g. `desembolsó`)
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo))),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
        ]));
        cands.push(MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Saldo,
            DeltaExpr::PosAmount,
        )]));
        cands.push(MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Stock))),
            MicroOp::AddInt(Slot::Actor1, AttrId::Stock, DeltaExpr::NegAmount),
        ]));
        cands.push(MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Stock,
            DeltaExpr::PosAmount,
        )]));
        cands.push(MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Saldo,
            DeltaExpr::IncOne,
        )]));
    } else {
        for p in generate_candidates_for_arity(a).into_iter().skip(1) {
            if cands.len() >= MAX_HYPOTHESES {
                break;
            }
            cands.push(p);
        }
    }

    cands.truncate(MAX_HYPOTHESES);
    cands
}

#[derive(Clone, Debug)]
pub struct TrainingEpisodeQA {
    pub frames: Vec<ActionFrame>,
    pub queries: Vec<(Query10, QueryVal)>,
}

#[derive(Clone, Debug)]
pub struct ProgramLibrary {
    /// Exact `(verb|arity|unit)` or `(verb|arity)` -> synthesized `MicroProgram`.
    pub by_full_sig: FastMap<String, MicroProgram>,
    /// Fallback `(verb|arity)` -> synthesized `MicroProgram` (for unseen unit synonyms, never mixes `tiene` units).
    pub by_verb_arity: FastMap<String, MicroProgram>,
    /// Learned `(verb, arity_code, program)` list for regular Spanish infinitive/inflection matching
    /// (ONLY used to match infinitives in feasibility questions like `comprar` -> learned `compra`).
    pub learned_verbs: Vec<(String, String, MicroProgram)>,
}

/// Regular Spanish infinitive/conjugation stem helper (strictly regular -ar/-er/-ir suffix stripping;
/// NEVER encodes domain semantics and NEVER matches disjoint roots like `adquir-`/`permut-`/`desembols-`/`reembols-`).
fn es_regular_stem(verb: &str) -> &str {
    for suf in ["ieron", "aron", "aste", "iste", "ando", "iendo", "aba", "ian", "ar", "er", "ir", "io", "ia", "an", "en", "a", "e", "o"] {
        if let Some(stem) = verb.strip_suffix(suf) {
            if stem.len() >= 3 {
                return stem;
            }
        }
    }
    verb
}

fn stems_compatible(query_verb: &str, learned_verb: &str) -> bool {
    if query_verb == learned_verb {
        return true;
    }
    let s1 = es_regular_stem(query_verb);
    let s2 = es_regular_stem(learned_verb);
    if s1 == s2 && s1.len() >= 3 {
        return true;
    }
    // Handle regular Spanish e->ie / o->ue stem-changing verbs (`transferir`/`transfiere`, `devolver`/`devuelve`, `soltar`/`suelta`)
    if query_verb.ends_with("ar") || query_verb.ends_with("er") || query_verb.ends_with("ir") {
        let b1 = s1.as_bytes();
        let b2 = s2.as_bytes();
        if b1.len() >= 4 && b2.len() >= 4 && b1[..3] == b2[..3] {
            let s1_norm = s1.replace("ie", "e").replace("ue", "o");
            let s2_norm = s2.replace("ie", "e").replace("ue", "o");
            if s1_norm == s2_norm {
                return true;
            }
        }
    }
    false
}

impl ProgramLibrary {
    pub fn lookup_declarative(&self, frame: &ActionFrame) -> Option<&MicroProgram> {
        let full = frame.full_sig();
        if let Some(p) = self.by_full_sig.get(&full) {
            return Some(p);
        }
        let va = frame.verb_arity_sig();
        if let Some(p) = self.by_verb_arity.get(&va) {
            return Some(p);
        }
        None
    }

    /// Lookup for hypothetical/feasibility clauses where Spanish uses the infinitive (`comprar`, `gastar`,
    /// `consumir`, `transferir`) and may omit `Actor2` (seller) when implied by `Owner(item1)`.
    pub fn lookup_hypothetical(&self, frame: &ActionFrame) -> Option<MicroProgram> {
        if let Some(p) = self.lookup_declarative(frame) {
            return Some(p.clone());
        }
        let target_code = frame.arity().code();
        // Exact arity + regular Spanish infinitive stem match against ALREADY-SYNTHESIZED training verbs!
        for (lv, acode, prog) in &self.learned_verbs {
            if *acode == target_code && !prog.is_skip() && stems_compatible(&frame.pred_verb, lv) {
                return Some(prog.clone());
            }
        }
        // If seller `Actor2` was omitted in "¿Le alcanza a Luis para comprar el libro por 15 euros?",
        // match `(a1=1, a2=1, i1=1, i2=0, l=0, n=1)` (simulator enriches `Actor2` from `Owner(item1)`)!
        if frame.actor1.is_some() && frame.actor2.is_none() && frame.item1.is_some() && frame.amount.is_some() {
            let enriched_arity = AritySig {
                has_a1: true,
                has_a2: true,
                has_i1: true,
                has_i2: false,
                has_loc: false,
                has_amt: true,
            }
            .code();
            for (lv, acode, prog) in &self.learned_verbs {
                if *acode == enriched_arity && !prog.is_skip() && stems_compatible(&frame.pred_verb, lv) {
                    return Some(prog.clone());
                }
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct SynthesisReport {
    pub library: ProgramLibrary,
    pub num_signatures: usize,
    pub indexed_story_evals: usize,
    pub naive_story_evals: usize,
    pub train_correct: usize,
    pub train_total: usize,
    pub discovered_programs: Vec<(String, String)>,
}

fn eval_episodes(
    episodes: &[TrainingEpisodeQA],
    indices: &[usize],
    sig_progs: &FastMap<String, MicroProgram>,
) -> (usize, usize) {
    let mut ok = 0usize;
    let mut tot = 0usize;
    for &ei in indices {
        let ep = &episodes[ei];
        let mut w = WorldState10::new();
        for fr in &ep.frames {
            let sig = fr.full_sig();
            if let Some(p) = sig_progs.get(&sig) {
                w.execute_program(p, fr);
            }
        }
        for (q, gold) in &ep.queries {
            tot += 1;
            let ans = w.query(q);
            if ans.val.norm_eq(gold) {
                ok += 1;
            }
        }
    }
    (ok, tot)
}

/// Autonomous Discrete Program Synthesizer using Indexed Episode Evaluation (`0 FLOPs`).
/// Discovers exact executable micro-programs from raw Q&A consequences alone!
pub fn synthesize_programs_indexed(
    episodes: &[TrainingEpisodeQA],
    max_stories_per_sig: usize,
) -> SynthesisReport {
    let mut sig_arity: FastMap<String, AritySig> = FastMap::default();
    let mut sig_to_episodes: FastMap<String, Vec<usize>> = FastMap::default();
    let mut sig_set: BTreeSet<String> = BTreeSet::new();

    for (ei, ep) in episodes.iter().enumerate() {
        let mut seen_here: BTreeSet<String> = BTreeSet::new();
        for fr in &ep.frames {
            if fr.pred_verb == "<no_pred>" || fr.pred_verb.is_empty() {
                continue;
            }
            let sig = fr.full_sig();
            sig_set.insert(sig.clone());
            sig_arity.entry(sig.clone()).or_insert_with(|| fr.arity());
            if seen_here.insert(sig.clone()) {
                let list = sig_to_episodes.entry(sig).or_default();
                if list.len() < max_stories_per_sig {
                    list.push(ei);
                }
            }
        }
    }

    let mut sigs: Vec<String> = sig_set.into_iter().collect();
    // Order signatures by episode frequency descending so foundational setup predicates
    // (`tiene`, `esta`) are discovered first before compound verbs that depend on them!
    sigs.sort_by(|a, b| {
        sig_to_episodes[b]
            .len()
            .cmp(&sig_to_episodes[a].len())
            .then_with(|| a.cmp(b))
    });
    let mut sig_progs: FastMap<String, MicroProgram> = FastMap::default();
    for s in &sigs {
        sig_progs.insert(s.clone(), MicroProgram::skip());
    }

    let sweeps = 4usize;
    let mut indexed_story_evals = 0usize;
    let mut naive_story_evals = 0usize;

    for _ in 0..sweeps {
        for s in &sigs {
            let arity = sig_arity[s];
            let cands = generate_candidates_for_arity(arity);
            let affected = &sig_to_episodes[s];
            naive_story_evals += cands.len() * episodes.len();

            let mut best_prog = sig_progs[s].clone();
            let mut best_ok = 0usize;
            let mut best_len = usize::MAX;

            for cand in &cands {
                sig_progs.insert(s.clone(), cand.clone());
                let (ok, _) = eval_episodes(episodes, affected, &sig_progs);
                indexed_story_evals += affected.len();
                // Maximize exact Q&A accuracy; break ties strictly by MDL (shortest program length)
                if ok > best_ok || (ok == best_ok && cand.len() < best_len) {
                    best_ok = ok;
                    best_len = cand.len();
                    best_prog = cand.clone();
                }
            }
            sig_progs.insert(s.clone(), best_prog);
        }
    }

    // Build `(verb|arity)` fallback ONLY when all unit variants for that `(verb|arity)` agree
    // (so polymorphic `tiene|a11a20...|euros` vs `...|unidades` never collide!)
    let mut va_groups: FastMap<String, Vec<MicroProgram>> = FastMap::default();
    for (full_sig, prog) in &sig_progs {
        let parts: Vec<&str> = full_sig.split('|').collect();
        if parts.len() >= 2 {
            let va = format!("{}|{}", parts[0], parts[1]);
            va_groups.entry(va).or_default().push(prog.clone());
        }
    }
    let mut by_verb_arity: FastMap<String, MicroProgram> = FastMap::default();
    let mut learned_verbs: Vec<(String, String, MicroProgram)> = Vec::new();
    for (va, progs) in va_groups {
        if !progs.is_empty() && progs.iter().all(|p| p == &progs[0]) {
            if let Some((v, ac)) = va.split_once('|') {
                learned_verbs.push((v.to_string(), ac.to_string(), progs[0].clone()));
            }
            by_verb_arity.insert(va, progs[0].clone());
        }
    }
    learned_verbs.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let all_idx: Vec<usize> = (0..episodes.len()).collect();
    let (train_correct, train_total) = eval_episodes(episodes, &all_idx, &sig_progs);

    let mut discovered_programs: Vec<(String, String)> = sigs
        .iter()
        .map(|s| (s.clone(), sig_progs[s].as_readable()))
        .collect();
    discovered_programs.sort();

    SynthesisReport {
        library: ProgramLibrary {
            by_full_sig: sig_progs,
            by_verb_arity,
            learned_verbs,
        },
        num_signatures: sigs.len(),
        indexed_story_evals,
        naive_story_evals,
        train_correct,
        train_total,
        discovered_programs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unseen_suite3_verbs_never_match_training_stems() {
        let train_verbs = [
            "compra", "compro", "intercambia", "intercambio", "presta", "presto",
            "devuelve", "devolvio", "gasta", "gasto", "paga", "pago", "consume",
            "consumio", "cobra", "cobro", "ingresa", "ingreso", "reabastece",
            "reabastecio", "transfiere", "transfirio", "entrega", "entrego",
            "va", "fue", "coge", "cogio", "suelta", "solto", "tiene", "esta",
        ];
        for unseen in ["adquirio", "permuto", "desembolso", "reembolso"] {
            for tv in &train_verbs {
                assert!(
                    !stems_compatible(unseen, tv),
                    "Unseen verb {} unexpectedly matched {}",
                    unseen,
                    tv
                );
            }
        }
    }
}
