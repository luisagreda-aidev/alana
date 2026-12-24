//! Module 1 — ALANA 0.9 Strictly Bounded O(1) World-State, Provenance & History Engine
//! + Entity-Relevance Gated Active Doubt Committee
//! + Bounded 3-Way Epistemic Frame Committee (`Confirmed | ModalRumor | RetroCorrection`).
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

/// Epistemic mode of a Spanish sentence framing prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpistemicMode {
    Confirmed,
    ModalRumor,
    RetroCorrection,
}

impl EpistemicMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            EpistemicMode::Confirmed => "Confirmed",
            EpistemicMode::ModalRumor => "ModalRumor",
            EpistemicMode::RetroCorrection => "RetroCorrection",
        }
    }
}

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
// ALANA 0.9 Entity-Relevance Gated + OOV Epistemic Frame Committee
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Hypothesis {
    pub id: u32,
    pub world: WorldState,
    pub predicate_bindings: Vec<(String, WorldOp)>,
    pub frame_bindings: Vec<(String, EpistemicMode)>,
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

    pub fn lookup_frame(&self, frame_key: &str) -> Option<EpistemicMode> {
        for (f, mode) in &self.frame_bindings {
            if f == frame_key {
                return Some(*mode);
            }
        }
        None
    }
}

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
    OovFrameAmbiguity { frame_key: String, raw_frame: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClarifyingQuestion {
    pub text: String,
    pub target_predicate: Option<String>,
    pub target_frame: Option<(String, String)>, // (frame_key, raw_frame)
    pub candidates: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommitteeDecision {
    Answer(QueryAnswer),
    Unanswerable {
        cause: AbstainCause,
        turn_id: u32,
    },
    Abstain {
        cause: AbstainCause,
        question: ClarifyingQuestion,
    },
}

/// Strictly bounded hypothesis committee (`<= MAX_HYPOTHESES = 8`) with:
/// - Provable Entity-Relevance Gate for unseen predicates AND OOV epistemic frames
/// - Bounded 3-Way Epistemic Frame Committee (`Confirmed | ModalRumor | RetroCorrection`)
#[derive(Clone, Debug)]
pub struct CommitteeState09 {
    pub hypotheses: Vec<Hypothesis>,
    pub search_incomplete: bool,
    pub next_hyp_id: u32,
    pub branched_predicates: Vec<String>,
    /// Ordered list of `(frame_key, raw_frame)` that opened a 3-way epistemic committee in this story.
    pub branched_frames: Vec<(String, String)>,
    pub audit_notes: Vec<IgnoredDistractorNote>,
    pub distractors_gated: u32,
    pub oov_frames_gated_opened: u32,
    pub oov_frames_ignored: u32,
    pub gate_checks: u32,
}

impl Default for CommitteeState09 {
    fn default() -> Self {
        Self::new()
    }
}

impl CommitteeState09 {
    pub fn new() -> Self {
        Self {
            hypotheses: vec![Hypothesis {
                id: 0,
                world: WorldState::new(),
                predicate_bindings: Vec::new(),
                frame_bindings: Vec::new(),
                branch_reasons: Vec::new(),
            }],
            search_incomplete: false,
            next_hyp_id: 1,
            branched_predicates: Vec::new(),
            branched_frames: Vec::new(),
            audit_notes: Vec::new(),
            distractors_gated: 0,
            oov_frames_gated_opened: 0,
            oov_frames_ignored: 0,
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

    pub fn touches_tracked_entity(
        &mut self,
        candidate_events: &[(WorldOp, Event)],
        sentence_arg_norms: &[String],
    ) -> bool {
        self.gate_checks += 1;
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

    /// Provable O(1) Entity/Relation-Relevance Gated 3-Way Epistemic Frame step!
    /// When an incoming sentence carries an Out-Of-Vocabulary (OOV) framing prefix:
    ///   - If the sentence is an irrelevant distractor (base op == Skip AND touches NO tracked entity),
    ///     ignore it cleanly without multiplying hypotheses.
    ///   - Otherwise (touches a tracked entity OR proposes a target relation mutation),
    ///     NEVER silently assume `Confirmed`! Open the bounded 3-Way Epistemic Frame Committee
    ///     (`Confirmed` vs. `ModalRumor` vs. `RetroCorrection`) within `MAX_HYPOTHESES = 8`.
    pub fn step_oov_frame_gated(
        &mut self,
        turn_id: u32,
        frame_key: &str,
        raw_frame: &str,
        tri_events: &[(EpistemicMode, Event); 3],
        sentence_arg_norms: &[String],
    ) -> UnseenStepOutcome {
        let base_ev = &tri_events[0].1;
        let proposes_relation =
            base_ev.op != WorldOp::Skip && !base_ev.arg1.is_empty() && !base_ev.arg2.is_empty();
        let cand_pairs: Vec<(WorldOp, Event)> = tri_events
            .iter()
            .map(|(_, ev)| (ev.op, ev.clone()))
            .collect();
        let touches_tracked = self.touches_tracked_entity(&cand_pairs, sentence_arg_norms);

        if !touches_tracked && !proposes_relation {
            self.oov_frames_ignored += 1;
            self.distractors_gated += 1;
            if self.audit_notes.len() >= MAX_AUDIT_NOTES {
                self.audit_notes.remove(0);
            }
            self.audit_notes.push(IgnoredDistractorNote {
                turn_id,
                pred_sig: format!("oov_frame:{}", frame_key),
                args: sentence_arg_norms.iter().take(4).cloned().collect(),
            });
            for h in self.hypotheses.iter_mut() {
                h.world.metrics.total_turns += 1;
                if h.world.metrics.max_ops_single_turn == 0 {
                    h.world.metrics.max_ops_single_turn = 1;
                }
                h.world.metrics.sum_ops_all_turns += 1;
            }
            return UnseenStepOutcome::DistractorIgnored;
        }

        self.oov_frames_gated_opened += 1;
        if !self.branched_frames.iter().any(|(k, _)| k == frame_key) {
            self.branched_frames
                .push((frame_key.to_string(), raw_frame.to_string()));
        }

        let mut next = Vec::with_capacity(MAX_HYPOTHESES);
        for h in self.hypotheses.drain(..) {
            if let Some(bound_mode) = h.lookup_frame(frame_key) {
                let mut child = h;
                if let Some((_, ev)) = tri_events.iter().find(|(m, _)| *m == bound_mode) {
                    child.world.apply(ev);
                }
                next.push(child);
            } else {
                for (mode, ev) in tri_events {
                    if next.len() >= MAX_HYPOTHESES {
                        self.search_incomplete = true;
                        break;
                    }
                    let mut child = h.clone();
                    child.id = self.next_hyp_id;
                    self.next_hyp_id += 1;
                    child.frame_bindings.push((frame_key.to_string(), *mode));
                    child
                        .branch_reasons
                        .push(format!("frame:{}={}", frame_key, mode.as_str()));
                    child.world.apply(ev);
                    next.push(child);
                }
            }
        }
        if next.is_empty() {
            self.search_incomplete = true;
        }
        self.hypotheses = next;
        UnseenStepOutcome::Branched
    }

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

    /// Synthesize the single minimal Spanish clarifying question for an OOV framing prefix.
    pub fn format_frame_question(raw_frame: &str) -> String {
        format!(
            "Cuando introduces una frase con «{}», ¿debo tratarla como dato confirmado, rumor/duda o corrección retroactiva?",
            raw_frame
        )
    }

    /// Collapse the live committee upon receiving 1 user/oracle clarification for an OOV framing prefix.
    #[allow(dead_code)]
    pub fn revise_frame_mode(&mut self, frame_key: &str, mode: EpistemicMode) -> usize {
        self.hypotheses
            .retain(|h| h.lookup_frame(frame_key).map(|m| m == mode).unwrap_or(true));
        self.branched_frames.retain(|(k, _)| k != frame_key);
        self.hypotheses.len()
    }

    pub fn query_committee(&self, q: &Query) -> CommitteeDecision {
        if self.search_incomplete || self.hypotheses.is_empty() {
            if let Some((fkey, fraw)) = self.branched_frames.first() {
                return CommitteeDecision::Abstain {
                    cause: AbstainCause::OovFrameAmbiguity {
                        frame_key: fkey.clone(),
                        raw_frame: fraw.clone(),
                    },
                    question: ClarifyingQuestion {
                        text: Self::format_frame_question(fraw),
                        target_predicate: None,
                        target_frame: Some((fkey.clone(), fraw.clone())),
                        candidates: vec![
                            "dato confirmado".into(),
                            "rumor/duda".into(),
                            "corrección retroactiva".into(),
                        ],
                    },
                };
            }
            return CommitteeDecision::Abstain {
                cause: AbstainCause::IncompleteSearch,
                question: ClarifyingQuestion {
                    text: format!(
                        "Búsqueda de hipótesis incompleta (> {} mundos posibles). ¿Cuál es el estado confirmado de '{}' ({})?",
                        MAX_HYPOTHESES, q.entity, q.rel_type.as_str()
                    ),
                    target_predicate: self.branched_predicates.first().cloned(),
                    target_frame: None,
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
                    target_frame: None,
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

        // Disagreeing hypotheses: prioritize OOV framing prefix ambiguity!
        if let Some((fkey, fraw)) = self.branched_frames.first() {
            return CommitteeDecision::Abstain {
                cause: AbstainCause::OovFrameAmbiguity {
                    frame_key: fkey.clone(),
                    raw_frame: fraw.clone(),
                },
                question: ClarifyingQuestion {
                    text: Self::format_frame_question(fraw),
                    target_predicate: None,
                    target_frame: Some((fkey.clone(), fraw.clone())),
                    candidates: vec![
                        "dato confirmado".into(),
                        "rumor/duda".into(),
                        "corrección retroactiva".into(),
                    ],
                },
            };
        }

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
                target_frame: None,
                candidates: cands,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_oov_frame_3way_blocks_silent_confirmed_and_collapses_in_1_turn() {
        let mut comm = CommitteeState09::new();
        comm.step_known(&Event::simple(1, 1, WorldOp::SetFact, "paquete", "Sofía", RelType::Owner));

        let tri = [
            (EpistemicMode::Confirmed, Event::simple(2, 2, WorldOp::SetFact, "paquete", "Tomás", RelType::Owner)),
            (EpistemicMode::ModalRumor, Event::simple(2, 2, WorldOp::TentativeModal, "paquete", "Tomás", RelType::Owner)),
            (EpistemicMode::RetroCorrection, Event::simple(2, 2, WorldOp::RetroCorrect, "paquete", "Tomás", RelType::Owner)),
        ];
        let out = comm.step_oov_frame_gated(2, "presuntamente", "Presuntamente", &tri, &["tomas".into(), "paquete".into()]);
        assert_eq!(out, UnseenStepOutcome::Branched);
        assert_eq!(comm.hypotheses.len(), 3);

        let q = Query { entity: "paquete".into(), rel_type: RelType::Owner, kind: QueryKind::Now };
        match comm.query_committee(&q) {
            CommitteeDecision::Abstain { cause: AbstainCause::OovFrameAmbiguity { frame_key, .. }, question } => {
                assert_eq!(frame_key, "presuntamente");
                assert!(question.text.contains("«Presuntamente»"));
            }
            other => panic!("Expected OovFrameAmbiguity abstain, got {:?}", other),
        }

        // 1-turn clarification collapses cleanly to the exact surviving world!
        let rem = comm.revise_frame_mode("presuntamente", EpistemicMode::ModalRumor);
        assert_eq!(rem, 1);
        match comm.query_committee(&q) {
            CommitteeDecision::Answer(ans) => {
                assert_eq!(ans.value.as_deref(), Some("Sofía"));
                assert!(ans.has_tentative_flag);
            }
            other => panic!("Expected Answer(Sofía) after 1-turn collapse, got {:?}", other),
        }
    }

    #[test]
    fn test_oov_frame_unanimous_later_overwrite_answers_with_zero_errors() {
        let mut comm = CommitteeState09::new();
        let tri = [
            (EpistemicMode::Confirmed, Event::simple(1, 1, WorldOp::SetFact, "paquete", "Sofía", RelType::Owner)),
            (EpistemicMode::ModalRumor, Event::simple(1, 1, WorldOp::TentativeModal, "paquete", "Sofía", RelType::Owner)),
            (EpistemicMode::RetroCorrection, Event::simple(1, 1, WorldOp::RetroCorrect, "paquete", "Sofía", RelType::Owner)),
        ];
        comm.step_oov_frame_gated(1, "boletin vespertino", "Boletín vespertino", &tri, &["sofia".into(), "paquete".into()]);
        // Later confirmed update overwrites current owner in all 3 hypotheses
        comm.step_known(&Event::simple(2, 2, WorldOp::SetFact, "paquete", "Tomás", RelType::Owner));
        let q_now = Query { entity: "paquete".into(), rel_type: RelType::Owner, kind: QueryKind::Now };
        match comm.query_committee(&q_now) {
            CommitteeDecision::Answer(ans) => assert_eq!(ans.value.as_deref(), Some("Tomás")),
            other => panic!("Expected unanimous Answer(Tomás), got {:?}", other),
        }
    }
}
