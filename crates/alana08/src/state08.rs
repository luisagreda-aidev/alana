//! Module 1 — ALANA 0.8 Strictly Bounded O(1) World-State, Provenance & History Engine
//! + Entity-Relevance Gated Active Doubt Committee (`CommitteeState08`).
//!
//! Compile-time O(1) bounds:
//! - `MAX_FOLLOWERS = 16`
//! - `MAX_HISTORY_PER_KEY = 16`
//! - `MAX_HYPOTHESES = 8`
//! - `MAX_AUDIT_NOTES = 16`
//! Zero floating-point operations (`0 FLOPs`), zero quadratic scans.

use crate::hash_sha::{FastMap, FastSet};

pub const MAX_FOLLOWERS: usize = 16;
pub const MAX_HISTORY_PER_KEY: usize = 16;
pub const MAX_HYPOTHESES: usize = 8;
pub const MAX_AUDIT_NOTES: usize = 16;

/// Normalize Spanish/English entity or value string (lowercase, strip accents/articles/punct).
pub fn norm_key(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.trim().chars() {
        let mapped = match ch {
            'Á' | 'À' | 'Â' | 'Ä' | 'á' | 'à' | 'â' | 'ä' => 'a',
            'É' | 'È' | 'Ê' | 'Ë' | 'é' | 'è' | 'ê' | 'ë' => 'e',
            'Í' | 'Ì' | 'Î' | 'Ï' | 'í' | 'ì' | 'î' | 'ï' => 'i',
            'Ó' | 'Ò' | 'Ô' | 'Ö' | 'ó' | 'ò' | 'ô' | 'ö' => 'o',
            'Ú' | 'Ù' | 'Û' | 'Ü' | 'ú' | 'ù' | 'û' | 'ü' => 'u',
            'Ñ' | 'ñ' => 'n',
            c if c.is_alphanumeric() || c == ' ' || c == '_' || c == '-' => {
                c.to_ascii_lowercase()
            }
            _ => continue,
        };
        out.push(mapped);
    }
    let collapsed: Vec<&str> = out.split_whitespace().collect();
    let mut joined = collapsed.join(" ");
    for art in ["el ", "la ", "los ", "las ", "un ", "una ", "al ", "del ", "the "] {
        if let Some(rest) = joined.strip_prefix(art) {
            joined = rest.to_string();
            break;
        }
    }
    joined
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelType {
    Owner,
    Location,
    Color,
    City,
}

impl RelType {
    pub fn as_str(&self) -> &'static str {
        match self {
            RelType::Owner => "owner",
            RelType::Location => "location",
            RelType::Color => "color",
            RelType::City => "city",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Polarity {
    Positive,
    Negative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Modality {
    Certain,
    Tentative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorldOp {
    SetFact,
    Transfer,
    MoveFollow,
    PickUp,
    DropFreeze,
    NegateRevoke,
    RetroCorrect,
    TentativeModal,
    Skip,
}

impl WorldOp {
    pub fn as_str(&self) -> &'static str {
        match self {
            WorldOp::SetFact => "SetFact",
            WorldOp::Transfer => "Transfer",
            WorldOp::MoveFollow => "MoveFollow",
            WorldOp::PickUp => "PickUp",
            WorldOp::DropFreeze => "DropFreeze",
            WorldOp::NegateRevoke => "NegateRevoke",
            WorldOp::RetroCorrect => "RetroCorrect",
            WorldOp::TentativeModal => "TentativeModal",
            WorldOp::Skip => "Skip",
        }
    }
}

pub const SPANISH_ACTION_OPS: [WorldOp; 6] = [
    WorldOp::Skip,
    WorldOp::MoveFollow,
    WorldOp::PickUp,
    WorldOp::DropFreeze,
    WorldOp::Transfer,
    WorldOp::SetFact,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub turn_id: u32,
    pub source_id: u32,
    pub op: WorldOp,
    pub arg1: String,
    pub arg2: String,
    pub arg3: Option<String>,
    pub rel_type: RelType,
    pub polarity: Polarity,
    pub modality: Modality,
    pub retro_first: bool,
}

impl Event {
    pub fn simple(
        turn_id: u32,
        source_id: u32,
        op: WorldOp,
        arg1: impl Into<String>,
        arg2: impl Into<String>,
        rel_type: RelType,
    ) -> Self {
        let polarity = if op == WorldOp::NegateRevoke {
            Polarity::Negative
        } else {
            Polarity::Positive
        };
        let modality = if op == WorldOp::TentativeModal {
            Modality::Tentative
        } else {
            Modality::Certain
        };
        Self {
            turn_id,
            source_id,
            op,
            arg1: arg1.into(),
            arg2: arg2.into(),
            arg3: None,
            rel_type,
            polarity,
            modality,
            retro_first: false,
        }
    }

    pub fn transfer3(
        turn_id: u32,
        source_id: u32,
        sender: impl Into<String>,
        object: impl Into<String>,
        recipient: impl Into<String>,
    ) -> Self {
        Self {
            turn_id,
            source_id,
            op: WorldOp::Transfer,
            arg1: sender.into(),
            arg2: object.into(),
            arg3: Some(recipient.into()),
            rel_type: RelType::Owner,
            polarity: Polarity::Positive,
            modality: Modality::Certain,
            retro_first: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub value: String,
    pub norm_value: String,
    pub turn_id: u32,
    pub source_id: u32,
    pub certainty: Modality,
    pub revoked: bool,
    pub is_correction: bool,
}

impl Record {
    fn new(value: &str, turn_id: u32, source_id: u32, certainty: Modality, is_correction: bool) -> Self {
        Self {
            value: value.to_string(),
            norm_value: norm_key(value),
            turn_id,
            source_id,
            certainty,
            revoked: false,
            is_correction,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SlotState {
    pub first_record: Option<Record>,
    pub current: Option<Record>,
    pub history: Vec<Record>,
    pub before_map: Vec<(String, Record)>,
    pub tentative: Option<Record>,
}

impl SlotState {
    fn push_history(&mut self, rec: Record) {
        if self.history.len() >= MAX_HISTORY_PER_KEY {
            self.history.remove(0);
        }
        self.history.push(rec);
    }

    fn set_before(&mut self, dest_norm: String, prev: Record) {
        for (k, v) in self.before_map.iter_mut() {
            if *k == dest_norm {
                *v = prev;
                return;
            }
        }
        if self.before_map.len() >= MAX_HISTORY_PER_KEY {
            self.before_map.remove(0);
        }
        self.before_map.push((dest_norm, prev));
    }

    fn get_before(&self, ref_norm: &str) -> Option<&Record> {
        for (k, v) in self.before_map.iter() {
            if k == ref_norm {
                return Some(v);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TurnBudgetMetrics {
    pub reads: u32,
    pub writes: u32,
    pub follower_hops: u32,
    pub total_turns: u32,
    pub max_ops_single_turn: u32,
    pub sum_ops_all_turns: u64,
}

#[derive(Clone, Debug, Default)]
pub struct WorldState {
    pub slots: FastMap<(String, RelType), SlotState>,
    pub followers: FastMap<String, Vec<String>>,
    pub carried_by: FastMap<String, String>,
    /// Incremental O(1) index of all entities & relation-objects tracked in this world state.
    pub tracked_entities: FastSet<String>,
    pub overflow: bool,
    pub metrics: TurnBudgetMetrics,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryKind {
    Now,
    First,
    Before(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    pub entity: String,
    pub rel_type: RelType,
    pub kind: QueryKind,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryAnswer {
    pub value: Option<String>,
    pub norm_value: Option<String>,
    pub turn_id: u32,
    pub source_id: u32,
    pub certainty: Modality,
    pub has_tentative_flag: bool,
    pub tentative_value: Option<String>,
    pub is_correction: bool,
    pub provenance_note: &'static str,
}

impl WorldState {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_tracked(&self, norm: &str) -> bool {
        !norm.is_empty() && self.tracked_entities.contains(norm)
    }

    #[inline]
    fn track(&mut self, norm: &str) {
        if !norm.is_empty() {
            self.tracked_entities.insert(norm.to_string());
        }
    }

    fn write_fact(
        &mut self,
        entity_norm: &str,
        rel: RelType,
        val: &str,
        turn_id: u32,
        source_id: u32,
        is_correction: bool,
        t_ops: &mut u32,
    ) {
        if entity_norm.is_empty() || val.trim().is_empty() {
            return;
        }
        let rec = Record::new(val, turn_id, source_id, Modality::Certain, is_correction);
        self.track(entity_norm);
        self.track(&rec.norm_value);
        let key = (entity_norm.to_string(), rel);
        self.metrics.reads += 1;
        *t_ops += 1;
        let slot = self.slots.entry(key).or_default();
        if slot.first_record.is_none() {
            slot.first_record = Some(rec.clone());
        }
        if let Some(old) = &slot.current {
            if !old.revoked && old.norm_value != rec.norm_value {
                slot.set_before(rec.norm_value.clone(), old.clone());
            }
        }
        slot.push_history(rec.clone());
        slot.current = Some(rec);
        self.metrics.writes += 1;
        *t_ops += 1;
    }

    fn detach_follower(&mut self, obj_norm: &str, t_ops: &mut u32) {
        self.metrics.reads += 1;
        *t_ops += 1;
        if let Some(prev_holder) = self.carried_by.remove(obj_norm) {
            if let Some(list) = self.followers.get_mut(&prev_holder) {
                list.retain(|x| x != obj_norm);
                self.metrics.writes += 1;
                *t_ops += 1;
            }
        }
    }

    fn attach_follower(&mut self, holder_norm: &str, obj_norm: &str, t_ops: &mut u32) {
        if holder_norm.is_empty() || obj_norm.is_empty() || holder_norm == obj_norm {
            return;
        }
        self.track(holder_norm);
        self.track(obj_norm);
        self.detach_follower(obj_norm, t_ops);
        let list = self.followers.entry(holder_norm.to_string()).or_default();
        if !list.iter().any(|x| x == obj_norm) {
            if list.len() >= MAX_FOLLOWERS {
                self.overflow = true;
                return;
            }
            list.push(obj_norm.to_string());
        }
        self.carried_by.insert(obj_norm.to_string(), holder_norm.to_string());
        self.metrics.writes += 1;
        *t_ops += 1;
    }

    fn sync_object_loc_to_holder(
        &mut self,
        holder_norm: &str,
        obj_norm: &str,
        turn_id: u32,
        source_id: u32,
        t_ops: &mut u32,
    ) {
        self.metrics.reads += 1;
        *t_ops += 1;
        let holder_loc = self
            .slots
            .get(&(holder_norm.to_string(), RelType::Location))
            .and_then(|s| s.current.as_ref())
            .filter(|r| !r.revoked)
            .map(|r| r.value.clone());
        if let Some(loc) = holder_loc {
            self.write_fact(obj_norm, RelType::Location, &loc, turn_id, source_id, false, t_ops);
        }
    }

    /// Apply one event in strictly O(1) bounded work (`<= O(MAX_FOLLOWERS)`).
    pub fn apply(&mut self, ev: &Event) {
        let mut t_ops = 0u32;
        self.metrics.total_turns += 1;

        let effective_op = if ev.modality == Modality::Tentative {
            WorldOp::TentativeModal
        } else {
            ev.op
        };

        match effective_op {
            WorldOp::Skip => {}
            WorldOp::SetFact => {
                let e_norm = norm_key(&ev.arg1);
                let v_norm = norm_key(&ev.arg2);
                self.write_fact(&e_norm, ev.rel_type, &ev.arg2, ev.turn_id, ev.source_id, false, &mut t_ops);
                if ev.rel_type == RelType::Owner {
                    self.attach_follower(&v_norm, &e_norm, &mut t_ops);
                    self.sync_object_loc_to_holder(&v_norm, &e_norm, ev.turn_id, ev.source_id, &mut t_ops);
                }
            }
            WorldOp::Transfer => {
                let (obj_norm, recip_raw) = if let Some(ref recip) = ev.arg3 {
                    (norm_key(&ev.arg2), recip.as_str())
                } else {
                    (norm_key(&ev.arg1), ev.arg2.as_str())
                };
                let recip_norm = norm_key(recip_raw);
                self.write_fact(&obj_norm, RelType::Owner, recip_raw, ev.turn_id, ev.source_id, false, &mut t_ops);
                self.attach_follower(&recip_norm, &obj_norm, &mut t_ops);
                self.sync_object_loc_to_holder(&recip_norm, &obj_norm, ev.turn_id, ev.source_id, &mut t_ops);
            }
            WorldOp::MoveFollow => {
                let holder_norm = norm_key(&ev.arg1);
                self.write_fact(&holder_norm, RelType::Location, &ev.arg2, ev.turn_id, ev.source_id, false, &mut t_ops);
                self.metrics.reads += 1;
                t_ops += 1;
                let carried: Vec<String> = self
                    .followers
                    .get(&holder_norm)
                    .map(|v| v.iter().take(MAX_FOLLOWERS).cloned().collect())
                    .unwrap_or_default();
                for obj_norm in carried {
                    self.metrics.follower_hops += 1;
                    self.write_fact(&obj_norm, RelType::Location, &ev.arg2, ev.turn_id, ev.source_id, false, &mut t_ops);
                }
            }
            WorldOp::PickUp => {
                let holder_norm = norm_key(&ev.arg1);
                let obj_norm = norm_key(&ev.arg2);
                self.write_fact(&obj_norm, RelType::Owner, &ev.arg1, ev.turn_id, ev.source_id, false, &mut t_ops);
                self.attach_follower(&holder_norm, &obj_norm, &mut t_ops);
                self.sync_object_loc_to_holder(&holder_norm, &obj_norm, ev.turn_id, ev.source_id, &mut t_ops);
            }
            WorldOp::DropFreeze => {
                let holder_norm = norm_key(&ev.arg1);
                let obj_norm = norm_key(&ev.arg2);
                self.sync_object_loc_to_holder(&holder_norm, &obj_norm, ev.turn_id, ev.source_id, &mut t_ops);
                self.detach_follower(&obj_norm, &mut t_ops);
                self.metrics.reads += 1;
                t_ops += 1;
                let slot = self.slots.entry((obj_norm, RelType::Owner)).or_default();
                if let Some(cur) = &mut slot.current {
                    if cur.norm_value == holder_norm || holder_norm.is_empty() {
                        let mut rev = cur.clone();
                        rev.revoked = true;
                        rev.turn_id = ev.turn_id;
                        rev.source_id = ev.source_id;
                        slot.current = Some(rev);
                        self.metrics.writes += 1;
                        t_ops += 1;
                    }
                }
            }
            WorldOp::NegateRevoke => {
                let e_norm = norm_key(&ev.arg1);
                let val_norm = norm_key(&ev.arg2);
                self.metrics.reads += 1;
                t_ops += 1;
                let mut should_detach = false;
                if let Some(slot) = self.slots.get_mut(&(e_norm.clone(), ev.rel_type)) {
                    if let Some(cur) = &mut slot.current {
                        if !cur.revoked && (val_norm.is_empty() || cur.norm_value == val_norm) {
                            cur.revoked = true;
                            cur.turn_id = ev.turn_id;
                            cur.source_id = ev.source_id;
                            self.metrics.writes += 1;
                            t_ops += 1;
                            if ev.rel_type == RelType::Owner {
                                should_detach = true;
                            }
                        }
                    }
                }
                if should_detach {
                    self.detach_follower(&e_norm, &mut t_ops);
                }
            }
            WorldOp::RetroCorrect => {
                let e_norm = norm_key(&ev.arg1);
                let rec = Record::new(&ev.arg2, ev.turn_id, ev.source_id, Modality::Certain, true);
                self.track(&e_norm);
                self.track(&rec.norm_value);
                self.metrics.reads += 1;
                t_ops += 1;
                let slot = self.slots.entry((e_norm.clone(), ev.rel_type)).or_default();
                if ev.retro_first {
                    let prev_first_norm = slot.first_record.as_ref().map(|r| r.norm_value.clone());
                    slot.first_record = Some(rec.clone());
                    if let Some(old_f) = prev_first_norm {
                        for (_, prev_rec) in slot.before_map.iter_mut() {
                            if prev_rec.norm_value == old_f {
                                *prev_rec = rec.clone();
                            }
                        }
                    }
                    if slot.history.len() <= 1 {
                        slot.current = Some(rec.clone());
                        slot.history.clear();
                        slot.push_history(rec);
                    }
                } else {
                    if slot.history.len() <= 1 {
                        slot.first_record = Some(rec.clone());
                    }
                    if let Some(old) = &slot.current {
                        if !old.revoked && old.norm_value != rec.norm_value && slot.history.len() > 1 {
                            slot.set_before(rec.norm_value.clone(), old.clone());
                        }
                    }
                    slot.current = Some(rec.clone());
                    slot.push_history(rec);
                }
                self.metrics.writes += 1;
                t_ops += 1;
                if ev.rel_type == RelType::Owner && !ev.retro_first {
                    let v_norm = norm_key(&ev.arg2);
                    self.attach_follower(&v_norm, &e_norm, &mut t_ops);
                    self.sync_object_loc_to_holder(&v_norm, &e_norm, ev.turn_id, ev.source_id, &mut t_ops);
                }
            }
            WorldOp::TentativeModal => {
                let e_norm = norm_key(&ev.arg1);
                if !e_norm.is_empty() && !ev.arg2.trim().is_empty() {
                    let rec = Record::new(&ev.arg2, ev.turn_id, ev.source_id, Modality::Tentative, false);
                    self.track(&e_norm);
                    self.track(&rec.norm_value);
                    let slot = self.slots.entry((e_norm, ev.rel_type)).or_default();
                    slot.tentative = Some(rec);
                    self.metrics.writes += 1;
                    t_ops += 1;
                }
            }
        }

        if t_ops > self.metrics.max_ops_single_turn {
            self.metrics.max_ops_single_turn = t_ops;
        }
        self.metrics.sum_ops_all_turns += t_ops as u64;
    }

    /// Query the world state in strictly O(1) bounded reads (`<= MAX_HISTORY_PER_KEY`).
    pub fn query(&self, q: &Query) -> QueryAnswer {
        let e_norm = norm_key(&q.entity);
        let slot = match self.slots.get(&(e_norm, q.rel_type)) {
            Some(s) => s,
            None => {
                return QueryAnswer {
                    value: None,
                    norm_value: None,
                    turn_id: 0,
                    source_id: 0,
                    certainty: Modality::Certain,
                    has_tentative_flag: false,
                    tentative_value: None,
                    is_correction: false,
                    provenance_note: "no_record",
                };
            }
        };

        let tent_val = slot.tentative.as_ref().map(|r| r.value.clone());
        let has_tent = slot.tentative.is_some();

        match &q.kind {
            QueryKind::Now => match &slot.current {
                Some(r) if !r.revoked => QueryAnswer {
                    value: Some(r.value.clone()),
                    norm_value: Some(r.norm_value.clone()),
                    turn_id: r.turn_id,
                    source_id: r.source_id,
                    certainty: r.certainty,
                    has_tentative_flag: has_tent,
                    tentative_value: tent_val,
                    is_correction: r.is_correction,
                    provenance_note: if r.is_correction {
                        "corrected_current"
                    } else if has_tent {
                        "certain_with_tentative_flag"
                    } else {
                        "certain_current"
                    },
                },
                Some(r) => QueryAnswer {
                    value: None,
                    norm_value: None,
                    turn_id: r.turn_id,
                    source_id: r.source_id,
                    certainty: Modality::Certain,
                    has_tentative_flag: has_tent,
                    tentative_value: tent_val,
                    is_correction: false,
                    provenance_note: "revoked",
                },
                None => QueryAnswer {
                    value: None,
                    norm_value: None,
                    turn_id: slot.tentative.as_ref().map(|t| t.turn_id).unwrap_or(0),
                    source_id: slot.tentative.as_ref().map(|t| t.source_id).unwrap_or(0),
                    certainty: if has_tent { Modality::Tentative } else { Modality::Certain },
                    has_tentative_flag: has_tent,
                    tentative_value: tent_val,
                    is_correction: false,
                    provenance_note: if has_tent { "tentative_only" } else { "no_current" },
                },
            },
            QueryKind::First => match &slot.first_record {
                Some(r) => QueryAnswer {
                    value: Some(r.value.clone()),
                    norm_value: Some(r.norm_value.clone()),
                    turn_id: r.turn_id,
                    source_id: r.source_id,
                    certainty: r.certainty,
                    has_tentative_flag: has_tent,
                    tentative_value: tent_val,
                    is_correction: r.is_correction,
                    provenance_note: if r.is_correction { "corrected_first" } else { "first_record" },
                },
                None => QueryAnswer {
                    value: None,
                    norm_value: None,
                    turn_id: 0,
                    source_id: 0,
                    certainty: Modality::Certain,
                    has_tentative_flag: has_tent,
                    tentative_value: tent_val,
                    is_correction: false,
                    provenance_note: "no_first",
                },
            },
            QueryKind::Before(ref_val) => {
                let ref_norm = norm_key(ref_val);
                match slot.get_before(&ref_norm) {
                    Some(r) => QueryAnswer {
                        value: Some(r.value.clone()),
                        norm_value: Some(r.norm_value.clone()),
                        turn_id: r.turn_id,
                        source_id: r.source_id,
                        certainty: r.certainty,
                        has_tentative_flag: has_tent,
                        tentative_value: tent_val,
                        is_correction: r.is_correction,
                        provenance_note: "before_record",
                    },
                    None => QueryAnswer {
                        value: None,
                        norm_value: None,
                        turn_id: 0,
                        source_id: 0,
                        certainty: Modality::Certain,
                        has_tentative_flag: has_tent,
                        tentative_value: tent_val,
                        is_correction: false,
                        provenance_note: "no_before",
                    },
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ALANA 0.8 Entity-Relevance Gated Bounded Active Doubt Committee
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Hypothesis {
    pub id: u32,
    pub world: WorldState,
    pub predicate_bindings: Vec<(String, WorldOp)>,
    pub branch_reasons: Vec<String>,
}

impl Hypothesis {
    fn lookup_binding(&self, pred: &str) -> Option<WorldOp> {
        for (p, op) in &self.predicate_bindings {
            if p == pred {
                return Some(*op);
            }
        }
        None
    }
}

/// Bounded audit note logged when the Entity-Relevance Gate ignores an irrelevant unseen distractor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IgnoredDistractorNote {
    pub turn_id: u32,
    pub pred_sig: String,
    pub args: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnseenStepOutcome {
    Branched,
    DistractorIgnored,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AbstainCause {
    Revoked { turn_id: u32 },
    Absent,
    ModalOnly { turn_id: u32, tentative_value: String },
    IncompleteSearch,
    FollowerOverflow,
    HypothesisDisagreement,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClarifyingQuestion {
    pub text: String,
    pub target_predicate: Option<String>,
    pub candidates: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommitteeDecision {
    /// Unanimous confirmed fact -> GroundedCopyCite!
    Answer(QueryAnswer),
    /// Unanimous confirmed non-existence / revocation / modal-only -> HonestAbstain!
    Unanswerable {
        cause: AbstainCause,
        turn_id: u32,
    },
    /// Disagreeing live hypotheses -> ActiveClarify! OR IncompleteSearch / FollowerOverflow -> HonestAbstain!
    Abstain {
        cause: AbstainCause,
        question: ClarifyingQuestion,
    },
}

/// Strictly bounded hypothesis committee (`<= MAX_HYPOTHESES = 8`) with provable Entity-Relevance Gate.
#[derive(Clone, Debug)]
pub struct CommitteeState08 {
    pub hypotheses: Vec<Hypothesis>,
    pub search_incomplete: bool,
    pub next_hyp_id: u32,
    pub branched_predicates: Vec<String>,
    pub audit_notes: Vec<IgnoredDistractorNote>,
    pub distractors_gated: u32,
    pub gate_checks: u32,
}

impl Default for CommitteeState08 {
    fn default() -> Self {
        Self::new()
    }
}

impl CommitteeState08 {
    pub fn new() -> Self {
        Self {
            hypotheses: vec![Hypothesis {
                id: 0,
                world: WorldState::new(),
                predicate_bindings: Vec::new(),
                branch_reasons: Vec::new(),
            }],
            search_incomplete: false,
            next_hyp_id: 1,
            branched_predicates: Vec::new(),
            audit_notes: Vec::new(),
            distractors_gated: 0,
            gate_checks: 0,
        }
    }

    pub fn max_turn_ops(&self) -> u32 {
        self.hypotheses
            .iter()
            .map(|h| h.world.metrics.max_ops_single_turn)
            .max()
            .unwrap_or(0)
            * (self.hypotheses.len() as u32)
    }

    pub fn step_known(&mut self, ev: &Event) {
        for h in self.hypotheses.iter_mut() {
            h.world.apply(ev);
        }
    }

    /// Provable O(1) Entity-Relevance Gate:
    /// Returns `true` iff ANY extracted argument or sentence content token matches ANY tracked entity
    /// or tracked relation-object in ANY live hypothesis (`<= MAX_HYPOTHESES = 8`).
    pub fn touches_tracked_entity(
        &mut self,
        candidate_events: &[(WorldOp, Event)],
        sentence_arg_norms: &[String],
    ) -> bool {
        self.gate_checks += 1;
        // 1. Check all normalized non-empty arguments of candidate events
        for (_, ev) in candidate_events {
            let a1 = norm_key(&ev.arg1);
            let a2 = norm_key(&ev.arg2);
            let a3 = ev.arg3.as_deref().map(norm_key);
            for h in &self.hypotheses {
                if h.world.is_tracked(&a1)
                    || h.world.is_tracked(&a2)
                    || a3.as_deref().map(|x| h.world.is_tracked(x)).unwrap_or(false)
                {
                    return true;
                }
            }
        }
        // 2. Check extracted content tokens (guards against missed-role mentions of tracked entities)
        for tok_norm in sentence_arg_norms {
            if tok_norm.is_empty() {
                continue;
            }
            for h in &self.hypotheses {
                if h.world.is_tracked(tok_norm) {
                    return true;
                }
            }
        }
        false
    }

    /// Entity-Relevance Gated unseen-predicate step!
    /// - If NO extracted argument/token matches any tracked entity in live worlds -> log bounded
    ///   `IgnoredDistractorNote` (cap `MAX_AUDIT_NOTES = 16`) and return `DistractorIgnored`
    ///   WITHOUT multiplying hypotheses!
    /// - If ANY tracked entity is touched -> branch hypotheses normally up to `MAX_HYPOTHESES = 8`
    ///   and enforce `search_incomplete = true` if truncated!
    pub fn step_unseen_predicate_gated(
        &mut self,
        turn_id: u32,
        pred_sig: &str,
        candidate_events: &[(WorldOp, Event)],
        sentence_arg_norms: &[String],
    ) -> UnseenStepOutcome {
        if !self.touches_tracked_entity(candidate_events, sentence_arg_norms) {
            self.distractors_gated += 1;
            if self.audit_notes.len() >= MAX_AUDIT_NOTES {
                self.audit_notes.remove(0);
            }
            self.audit_notes.push(IgnoredDistractorNote {
                turn_id,
                pred_sig: pred_sig.to_string(),
                args: sentence_arg_norms.iter().take(4).cloned().collect(),
            });
            // Keep turn count aligned for metrics without mutating any tracked entity
            for h in self.hypotheses.iter_mut() {
                h.world.metrics.total_turns += 1;
                if h.world.metrics.max_ops_single_turn == 0 {
                    h.world.metrics.max_ops_single_turn = 1;
                }
                h.world.metrics.sum_ops_all_turns += 1;
            }
            return UnseenStepOutcome::DistractorIgnored;
        }
        self.step_unseen_predicate_events(pred_sig, candidate_events);
        UnseenStepOutcome::Branched
    }

    /// Ungated branching (used directly once entity-relevance gate passes, or in ablation comparisons).
    pub fn step_unseen_predicate_events(
        &mut self,
        pred_sig: &str,
        candidate_events: &[(WorldOp, Event)],
    ) {
        if !self.branched_predicates.iter().any(|p| p == pred_sig) {
            self.branched_predicates.push(pred_sig.to_string());
        }
        let mut next = Vec::with_capacity(MAX_HYPOTHESES);
        for h in self.hypotheses.drain(..) {
            if let Some(bound_op) = h.lookup_binding(pred_sig) {
                let mut child = h;
                if let Some((_, ev)) = candidate_events.iter().find(|(op, _)| *op == bound_op) {
                    child.world.apply(ev);
                }
                next.push(child);
            } else {
                for (op, ev) in candidate_events {
                    if next.len() >= MAX_HYPOTHESES {
                        self.search_incomplete = true;
                        break;
                    }
                    let mut child = h.clone();
                    child.id = self.next_hyp_id;
                    self.next_hyp_id += 1;
                    child.predicate_bindings.push((pred_sig.to_string(), *op));
                    child.branch_reasons.push(format!("{}={}", pred_sig, op.as_str()));
                    child.world.apply(ev);
                    next.push(child);
                }
            }
        }
        if next.is_empty() {
            self.search_incomplete = true;
        }
        self.hypotheses = next;
    }

    pub fn step_ambiguous_events(&mut self, candidates: &[Event], reason_tag: &str) {
        if candidates.is_empty() {
            return;
        }
        if candidates.len() == 1 {
            self.step_known(&candidates[0]);
            return;
        }
        let mut next = Vec::with_capacity(MAX_HYPOTHESES);
        for h in self.hypotheses.drain(..) {
            for (ci, ev) in candidates.iter().enumerate() {
                if next.len() >= MAX_HYPOTHESES {
                    self.search_incomplete = true;
                    break;
                }
                let mut child = h.clone();
                child.id = self.next_hyp_id;
                self.next_hyp_id += 1;
                child.branch_reasons.push(format!("{}:alt{}", reason_tag, ci));
                child.world.apply(ev);
                next.push(child);
            }
        }
        self.hypotheses = next;
    }

    /// Safe unanimous committee decision with exact epistemic cause attribution.
    pub fn query_committee(&self, q: &Query) -> CommitteeDecision {
        if self.search_incomplete || self.hypotheses.is_empty() {
            return CommitteeDecision::Abstain {
                cause: AbstainCause::IncompleteSearch,
                question: ClarifyingQuestion {
                    text: format!(
                        "Búsqueda de hipótesis incompleta (> {} mundos posibles). ¿Cuál es el estado confirmado de '{}' ({})?",
                        MAX_HYPOTHESES, q.entity, q.rel_type.as_str()
                    ),
                    target_predicate: self.branched_predicates.first().cloned(),
                    candidates: Vec::new(),
                },
            };
        }
        if self.hypotheses.iter().any(|h| h.world.overflow) {
            return CommitteeDecision::Abstain {
                cause: AbstainCause::FollowerOverflow,
                question: ClarifyingQuestion {
                    text: format!(
                        "Capacidad máxima de seguimiento ({}) superada. ¿Puedes confirmar qué porta cada persona?",
                        MAX_FOLLOWERS
                    ),
                    target_predicate: None,
                    candidates: Vec::new(),
                },
            };
        }

        let answers: Vec<QueryAnswer> = self.hypotheses.iter().map(|h| h.world.query(q)).collect();
        let first_norm = &answers[0].norm_value;
        let unanimous = answers.iter().all(|a| &a.norm_value == first_norm);

        if unanimous {
            if answers[0].value.is_some() {
                return CommitteeDecision::Answer(answers[0].clone());
            }
            if answers[0].provenance_note == "revoked" {
                return CommitteeDecision::Unanswerable {
                    cause: AbstainCause::Revoked { turn_id: answers[0].turn_id },
                    turn_id: answers[0].turn_id,
                };
            }
            if answers[0].has_tentative_flag {
                let tv = answers[0].tentative_value.clone().unwrap_or_default();
                return CommitteeDecision::Unanswerable {
                    cause: AbstainCause::ModalOnly {
                        turn_id: answers[0].turn_id,
                        tentative_value: tv,
                    },
                    turn_id: answers[0].turn_id,
                };
            }
            return CommitteeDecision::Unanswerable {
                cause: AbstainCause::Absent,
                turn_id: 0,
            };
        }

        // Disagreeing live hypotheses -> ActiveClarify!
        let mut cands: Vec<String> = Vec::new();
        for a in &answers {
            let label = a.value.clone().unwrap_or_else(|| "desconocido/ninguno".to_string());
            if !cands.iter().any(|c| norm_key(c) == norm_key(&label)) {
                cands.push(label);
            }
        }
        let target_pred = self.branched_predicates.first().cloned();
        let q_text = if let Some(ref pred) = target_pred {
            format!(
                "El predicado '{}' admite interpretaciones incompatibles para '{}' ({}): [{}]. ¿Cuál es el valor correcto?",
                pred, q.entity, q.rel_type.as_str(), cands.join(" | ")
            )
        } else {
            format!(
                "Interpretaciones en conflicto para '{}' ({}): [{}]. ¿Cuál aplica?",
                q.entity, q.rel_type.as_str(), cands.join(" | ")
            )
        };
        CommitteeDecision::Abstain {
            cause: AbstainCause::HypothesisDisagreement,
            question: ClarifyingQuestion {
                text: q_text,
                target_predicate: target_pred,
                candidates: cands,
            },
        }
    }

    pub fn revise_from_answer(&mut self, probe: &Query, observed: Option<&str>) -> usize {
        let obs_norm = observed.map(norm_key);
        self.hypotheses
            .retain(|h| h.world.query(probe).norm_value == obs_norm);
        self.hypotheses.len()
    }

    pub fn surviving_ops_for(&self, pred_sig: &str) -> Vec<WorldOp> {
        let mut ops = Vec::new();
        for h in &self.hypotheses {
            if let Some(op) = h.lookup_binding(pred_sig) {
                if !ops.contains(&op) {
                    ops.push(op);
                }
            }
        }
        ops
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entity_gate_blocks_distractor_explosion_and_preserves_tracked() {
        let mut comm = CommitteeState08::new();
        comm.step_known(&Event::simple(1, 1, WorldOp::SetFact, "proyector", "Héctor", RelType::Owner));

        // Inject 20 distinct unseen-verb distractors touching NO tracked entity
        for i in 0..20u32 {
            let pred = format!("verbo_dist_{}", i);
            let cands = vec![
                (WorldOp::Skip, Event::simple(2 + i, 2 + i, WorldOp::Skip, "", "", RelType::Location)),
                (WorldOp::SetFact, Event::simple(2 + i, 2 + i, WorldOp::SetFact, format!("ventana_{}", i), format!("edificio_{}", i), RelType::Location)),
            ];
            let outcome = comm.step_unseen_predicate_gated(
                2 + i,
                &pred,
                &cands,
                &[format!("ventana_{}", i), format!("edificio_{}", i)],
            );
            assert_eq!(outcome, UnseenStepOutcome::DistractorIgnored);
        }

        assert!(!comm.search_incomplete);
        assert_eq!(comm.hypotheses.len(), 1);
        assert_eq!(comm.distractors_gated, 20);
        assert_eq!(comm.audit_notes.len(), MAX_AUDIT_NOTES);

        let q = Query { entity: "proyector".into(), rel_type: RelType::Owner, kind: QueryKind::Now };
        match comm.query_committee(&q) {
            CommitteeDecision::Answer(a) => {
                assert_eq!(a.value.as_deref(), Some("Héctor"));
                assert_eq!(a.turn_id, 1);
            }
            other => panic!("Expected unanimous Answer, got {:?}", other),
        }
    }

    #[test]
    fn test_entity_gate_still_branches_and_enforces_incomplete_on_tracked_unseen() {
        let mut comm = CommitteeState08::new();
        comm.step_known(&Event::simple(1, 1, WorldOp::SetFact, "libro", "Ana", RelType::Owner));

        // Unseen verb touching tracked entity "libro" -> MUST branch!
        let cands = vec![
            (WorldOp::Skip, Event::simple(2, 2, WorldOp::Skip, "", "", RelType::Owner)),
            (WorldOp::Transfer, Event::transfer3(2, 2, "Ana", "libro", "Eva")),
        ];
        let out = comm.step_unseen_predicate_gated(2, "cedio", &cands, &["ana".into(), "libro".into(), "eva".into()]);
        assert_eq!(out, UnseenStepOutcome::Branched);
        assert_eq!(comm.hypotheses.len(), 2);
        let q = Query { entity: "libro".into(), rel_type: RelType::Owner, kind: QueryKind::Now };
        assert!(matches!(
            comm.query_committee(&q),
            CommitteeDecision::Abstain { cause: AbstainCause::HypothesisDisagreement, .. }
        ));

        // 3 more tracked unseen predicates => 2^4 = 16 > 8 => MUST trigger search_incomplete!
        for k in 0..3u32 {
            let c2 = vec![
                (WorldOp::Skip, Event::simple(3 + k, 3 + k, WorldOp::Skip, "", "", RelType::Owner)),
                (WorldOp::Transfer, Event::transfer3(3 + k, 3 + k, "Ana", "libro", "Luis")),
            ];
            let o2 = comm.step_unseen_predicate_gated(3 + k, &format!("p{}", k), &c2, &["libro".into()]);
            assert_eq!(o2, UnseenStepOutcome::Branched);
        }
        assert!(comm.search_incomplete);
        assert!(matches!(
            comm.query_committee(&q),
            CommitteeDecision::Abstain { cause: AbstainCause::IncompleteSearch, .. }
        ));
    }

    #[test]
    fn test_revoked_and_modal_only_return_exact_abstain_causes() {
        let mut c = CommitteeState08::new();
        c.step_known(&Event::simple(1, 1, WorldOp::SetFact, "proyector", "Bruno", RelType::Owner));
        c.step_known(&Event::simple(2, 2, WorldOp::NegateRevoke, "proyector", "Bruno", RelType::Owner));
        let q = Query { entity: "proyector".into(), rel_type: RelType::Owner, kind: QueryKind::Now };
        assert_eq!(
            c.query_committee(&q),
            CommitteeDecision::Unanswerable {
                cause: AbstainCause::Revoked { turn_id: 2 },
                turn_id: 2,
            }
        );

        let mut c2 = CommitteeState08::new();
        c2.step_known(&Event::simple(1, 1, WorldOp::TentativeModal, "Sofía", "León", RelType::City));
        let q2 = Query { entity: "Sofía".into(), rel_type: RelType::City, kind: QueryKind::Now };
        assert_eq!(
            c2.query_committee(&q2),
            CommitteeDecision::Unanswerable {
                cause: AbstainCause::ModalOnly { turn_id: 1, tentative_value: "León".into() },
                turn_id: 1,
            }
        );
    }
}
