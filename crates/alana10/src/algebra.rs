//! Module 1 — ALANA 0.10 Composable 6-Micro-Op Discrete World Algebra (`0 FLOPs`, strictly O(1))
//! + Transactional Pre-Step Snapshot Execution + Contradiction Guard + Entity-Gated Program Committee.
//!
//! Compile-time strict O(1) bounds:
//! - `MAX_PROG_LEN = 4`
//! - `MAX_LINKS = 16`
//! - `MAX_HISTORY = 16`
//! - `MAX_HYPOTHESES = 8`
//! - `MAX_SIM_DEPTH = 4`
//! - `MAX_CONTRADICTIONS = 16`

use std::collections::BTreeSet;

use crate::hash_sha::{FastMap, FastSet};

pub const MAX_PROG_LEN: usize = 4;
pub const MAX_LINKS: usize = 16;
pub const MAX_HISTORY: usize = 16;
pub const MAX_HYPOTHESES: usize = 8;
pub const MAX_SIM_DEPTH: usize = 4;
pub const MAX_CONTRADICTIONS: usize = 16;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Slot {
    Actor1,
    Actor2,
    Item1,
    Item2,
    Location,
}

impl Slot {
    pub fn as_str(&self) -> &'static str {
        match self {
            Slot::Actor1 => "actor1",
            Slot::Actor2 => "actor2",
            Slot::Item1 => "item1",
            Slot::Item2 => "item2",
            Slot::Location => "location",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RelId {
    Owner,
    Holder,
    Lender,
    Location,
}

impl RelId {
    pub fn as_str(&self) -> &'static str {
        match self {
            RelId::Owner => "owner",
            RelId::Holder => "holder",
            RelId::Lender => "lender",
            RelId::Location => "location",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AttrId {
    Saldo,
    Stock,
    Edad,
    Hora,
}

impl AttrId {
    pub fn as_str(&self) -> &'static str {
        match self {
            AttrId::Saldo => "saldo",
            AttrId::Stock => "stock",
            AttrId::Edad => "edad",
            AttrId::Hora => "hora",
        }
    }

    pub fn unit_plural(&self) -> &'static str {
        match self {
            AttrId::Saldo => "euros",
            AttrId::Stock => "unidades",
            AttrId::Edad => "años",
            AttrId::Hora => "horas",
        }
    }

    pub fn unit_singular(&self) -> &'static str {
        match self {
            AttrId::Saldo => "euro",
            AttrId::Stock => "unidad",
            AttrId::Edad => "año",
            AttrId::Hora => "hora",
        }
    }
}

/// Right-hand-side reference for `Bind`: reads either a direct frame slot or a relation value
/// from the **pre-step immutable snapshot** so simultaneous swaps never clobber each other!
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SlotRef {
    Direct(Slot),
    SnapshotRel(Slot, RelId),
}

impl SlotRef {
    pub fn as_readable(&self) -> String {
        match self {
            SlotRef::Direct(s) => s.as_str().to_string(),
            SlotRef::SnapshotRel(s, r) => format!("pre_{}({})", r.as_str(), s.as_str()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[allow(dead_code)]
pub enum DeltaExpr {
    PosAmount,
    NegAmount,
    IncOne,
    DecOne,
}

impl DeltaExpr {
    pub fn as_str(&self) -> &'static str {
        match self {
            DeltaExpr::PosAmount => "+amt",
            DeltaExpr::NegAmount => "-amt",
            DeltaExpr::IncOne => "+1",
            DeltaExpr::DecOne => "-1",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[allow(dead_code)]
pub enum SimpleCond {
    /// Checks `int_attr(slot, attr) >= frame.amount && frame.amount >= 0`.
    IntGe(Slot, AttrId),
    /// Checks `effective_rel(slot, rel) == expected_slot`.
    HasRel(Slot, RelId, Slot),
    /// Checks that if both slots have known active locations, they do not conflict.
    NotSameLocationConflict(Slot, Slot),
}

impl SimpleCond {
    pub fn as_readable(&self) -> String {
        match self {
            SimpleCond::IntGe(s, a) => format!("{}({})>=amt", a.as_str(), s.as_str()),
            SimpleCond::HasRel(s, r, e) => format!("{}({})=={}", r.as_str(), s.as_str(), e.as_str()),
            SimpleCond::NotSameLocationConflict(a, b) => {
                format!("loc_ok({},{})", a.as_str(), b.as_str())
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Cond {
    Single(SimpleCond),
    Both(SimpleCond, SimpleCond),
}

impl Cond {
    pub fn as_readable(&self) -> String {
        match self {
            Cond::Single(c) => c.as_readable(),
            Cond::Both(a, b) => format!("{} && {}", a.as_readable(), b.as_readable()),
        }
    }
}

/// The 6 Composable Discrete World Algebra Primitives (`0 FLOPs`, strictly O(1)).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MicroOp {
    /// 1. Set relation `rel(lhs) = rhs` (reads `rhs` from pre-step snapshot).
    Bind(Slot, RelId, SlotRef),
    /// 2. Revoke current relation `rel(slot)` while preserving full historical provenance.
    Unbind(Slot, RelId),
    /// 3. Attach carried/linked follower `(carrier, follower)` (`<= MAX_LINKS`) and propagate location.
    Link(Slot, Slot),
    /// 4. Detach follower `(carrier, follower)` preserving its current location.
    Unlink(Slot, Slot),
    /// 5. Exact signed `i64` arithmetic over numeric attribute `attr(slot) += delta`.
    AddInt(Slot, AttrId, DeltaExpr),
    /// 6. Precondition/invariant check; failure aborts commit, preserves state, logs ContradictionAlert.
    Guard(Cond),
}

impl MicroOp {
    pub fn as_readable(&self) -> String {
        match self {
            MicroOp::Bind(s, r, rhs) => format!("Bind({}, {}, {})", s.as_str(), r.as_str(), rhs.as_readable()),
            MicroOp::Unbind(s, r) => format!("Unbind({}, {})", s.as_str(), r.as_str()),
            MicroOp::Link(c, f) => format!("Link({}, {})", c.as_str(), f.as_str()),
            MicroOp::Unlink(c, f) => format!("Unlink({}, {})", c.as_str(), f.as_str()),
            MicroOp::AddInt(s, a, d) => format!("AddInt({}, {}, {})", s.as_str(), a.as_str(), d.as_str()),
            MicroOp::Guard(c) => format!("Guard({})", c.as_readable()),
        }
    }
}

/// Bounded micro-program (`len <= MAX_PROG_LEN = 4`). Empty program = `Skip` (no-op).
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MicroProgram {
    pub ops: Vec<MicroOp>,
}

impl MicroProgram {
    pub fn skip() -> Self {
        Self { ops: Vec::new() }
    }

    pub fn new(ops: Vec<MicroOp>) -> Self {
        assert!(ops.len() <= MAX_PROG_LEN, "MicroProgram exceeds MAX_PROG_LEN={}", MAX_PROG_LEN);
        Self { ops }
    }

    pub fn is_skip(&self) -> bool {
        self.ops.is_empty()
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn as_readable(&self) -> String {
        if self.ops.is_empty() {
            return "Skip".to_string();
        }
        let parts: Vec<String> = self.ops.iter().map(|op| op.as_readable()).collect();
        format!("[{}]", parts.join("; "))
    }
}

/// Abstract slot-presence arity signature of a parsed sentence (NEVER encodes verb semantics).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AritySig {
    pub has_a1: bool,
    pub has_a2: bool,
    pub has_i1: bool,
    pub has_i2: bool,
    pub has_loc: bool,
    pub has_amt: bool,
}

impl AritySig {
    pub fn code(&self) -> String {
        format!(
            "a1{}a2{}i1{}i2{}l{}n{}",
            self.has_a1 as u8,
            self.has_a2 as u8,
            self.has_i1 as u8,
            self.has_i2 as u8,
            self.has_loc as u8,
            self.has_amt as u8,
        )
    }
}

/// Structured multi-argument frame extracted from a Spanish turn (zero op semantics attached).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionFrame {
    pub turn_id: u32,
    pub pred_verb: String,
    pub unit_word: Option<String>,
    pub actor1: Option<String>,
    pub actor2: Option<String>,
    pub item1: Option<String>,
    pub item2: Option<String>,
    pub location: Option<String>,
    pub amount: Option<i64>,
    pub has_neg: bool,
}

impl ActionFrame {
    pub fn arity(&self) -> AritySig {
        AritySig {
            has_a1: self.actor1.is_some(),
            has_a2: self.actor2.is_some(),
            has_i1: self.item1.is_some(),
            has_i2: self.item2.is_some(),
            has_loc: self.location.is_some(),
            has_amt: self.amount.is_some(),
        }
    }

    /// Primary predicate signature: `(verb, arity)` (plus `unit_word` for specific lookup when present).
    pub fn full_sig(&self) -> String {
        if let Some(ref u) = self.unit_word {
            if !u.is_empty() && self.amount.is_some() {
                return format!("{}|{}|{}", self.pred_verb, self.arity().code(), norm_key(u));
            }
        }
        self.verb_arity_sig()
    }

    pub fn verb_arity_sig(&self) -> String {
        format!("{}|{}", self.pred_verb, self.arity().code())
    }

    pub fn slot_raw(&self, s: Slot) -> Option<&str> {
        match s {
            Slot::Actor1 => self.actor1.as_deref(),
            Slot::Actor2 => self.actor2.as_deref(),
            Slot::Item1 => self.item1.as_deref(),
            Slot::Item2 => self.item2.as_deref(),
            Slot::Location => self.location.as_deref(),
        }
    }

    pub fn slot_norm(&self, s: Slot) -> Option<String> {
        self.slot_raw(s).map(norm_key).filter(|x| !x.is_empty())
    }

    pub fn all_entity_norms(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(5);
        for s in [Slot::Actor1, Slot::Actor2, Slot::Item1, Slot::Item2, Slot::Location] {
            if let Some(n) = self.slot_norm(s) {
                if !out.contains(&n) {
                    out.push(n);
                }
            }
        }
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelRecord {
    pub value: String,
    pub norm_value: String,
    pub turn_id: u32,
    pub revoked: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RelSlotState {
    pub first: Option<RelRecord>,
    pub current: Option<RelRecord>,
    pub history: Vec<RelRecord>,
}

impl RelSlotState {
    fn push_history(&mut self, rec: RelRecord) {
        if self.history.len() >= MAX_HISTORY {
            self.history.remove(0);
        }
        self.history.push(rec);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntRecord {
    pub value: i64,
    pub turn_id: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IntSlotState {
    pub current: i64,
    pub last_turn: u32,
    pub initialized: bool,
    pub history: Vec<IntRecord>,
}

impl IntSlotState {
    fn push_history(&mut self, rec: IntRecord) {
        if self.history.len() >= MAX_HISTORY {
            self.history.remove(0);
        }
        self.history.push(rec);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContradictionKind {
    InsufficientFunds,
    InsufficientStock,
    OwnershipMismatch,
    HolderMismatch,
    LocationConflict,
    MissingSlot,
}

impl ContradictionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ContradictionKind::InsufficientFunds => "InsufficientFunds",
            ContradictionKind::InsufficientStock => "InsufficientStock",
            ContradictionKind::OwnershipMismatch => "OwnershipMismatch",
            ContradictionKind::HolderMismatch => "HolderMismatch",
            ContradictionKind::LocationConflict => "LocationConflict",
            ContradictionKind::MissingSlot => "MissingSlot",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContradictionAlert {
    pub turn: u32,
    pub kind: ContradictionKind,
    pub subject: String,
    pub expected: String,
    pub observed: String,
    pub needed_int: Option<i64>,
    pub available_int: Option<i64>,
    pub source_turns: Vec<u32>,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepOutcome {
    Committed,
    Rejected(ContradictionAlert),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TurnBudgetMetrics10 {
    pub reads: u32,
    pub writes: u32,
    pub follower_hops: u32,
    pub guard_checks: u32,
    pub total_turns: u32,
    pub max_ops_single_turn: u32,
    pub sum_ops_all_turns: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WorldState10 {
    pub rels: FastMap<(String, RelId), RelSlotState>,
    pub ints: FastMap<(String, AttrId), IntSlotState>,
    pub links: FastMap<String, Vec<String>>,
    pub carried_by: FastMap<String, String>,
    pub tracked_entities: FastSet<String>,
    pub contradictions: Vec<ContradictionAlert>,
    pub overflow: bool,
    pub metrics: TurnBudgetMetrics10,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub enum RelQueryKind {
    Now,
    First,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Query10 {
    Rel {
        entity: String,
        rel: RelId,
        kind: RelQueryKind,
    },
    IntAttr {
        entity: String,
        attr: AttrId,
    },
    HasContradiction,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum QueryVal {
    Entity(String),
    Int(i64),
    Bool(bool),
    None,
}

impl QueryVal {
    pub fn norm_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (QueryVal::Entity(a), QueryVal::Entity(b)) => norm_key(a) == norm_key(b),
            (QueryVal::Int(a), QueryVal::Int(b)) => a == b,
            (QueryVal::Bool(a), QueryVal::Bool(b)) => a == b,
            (QueryVal::None, QueryVal::None) => true,
            _ => false,
        }
    }

    pub fn display(&self) -> String {
        match self {
            QueryVal::Entity(s) => s.clone(),
            QueryVal::Int(v) => v.to_string(),
            QueryVal::Bool(b) => if *b { "sí".to_string() } else { "no".to_string() },
            QueryVal::None => "ninguno/desconocido".to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueryAnswer10 {
    pub val: QueryVal,
    pub turn_id: u32,
    pub provenance: &'static str,
}

impl WorldState10 {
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

    pub fn get_rel_now(&self, entity_norm: &str, rel: RelId) -> Option<&RelRecord> {
        if rel == RelId::Holder {
            if let Some(slot) = self.rels.get(&(entity_norm.to_string(), RelId::Holder)) {
                return slot.current.as_ref().filter(|r| !r.revoked);
            }
            // Fall back to Owner if Holder has never been explicitly overridden
            return self
                .rels
                .get(&(entity_norm.to_string(), RelId::Owner))
                .and_then(|s| s.current.as_ref())
                .filter(|r| !r.revoked);
        }
        self.rels
            .get(&(entity_norm.to_string(), rel))
            .and_then(|s| s.current.as_ref())
            .filter(|r| !r.revoked)
    }

    pub fn get_int_state(&self, entity_norm: &str, attr: AttrId) -> Option<&IntSlotState> {
        self.ints.get(&(entity_norm.to_string(), attr)).filter(|s| s.initialized)
    }

    pub fn get_int(&self, entity_norm: &str, attr: AttrId) -> i64 {
        self.ints
            .get(&(entity_norm.to_string(), attr))
            .map(|s| s.current)
            .unwrap_or(0)
    }

    pub fn int_history_turns(&self, entity_norm: &str, attr: AttrId) -> Vec<u32> {
        let mut turns = Vec::new();
        if let Some(st) = self.ints.get(&(entity_norm.to_string(), attr)) {
            for h in &st.history {
                if !turns.contains(&h.turn_id) {
                    turns.push(h.turn_id);
                }
            }
        }
        turns
    }

    fn write_rel(&mut self, entity_norm: &str, rel: RelId, val_raw: &str, turn_id: u32, t_ops: &mut u32) {
        let val_norm = norm_key(val_raw);
        if entity_norm.is_empty() || val_norm.is_empty() {
            return;
        }
        self.track(entity_norm);
        self.track(&val_norm);
        let rec = RelRecord {
            value: val_raw.to_string(),
            norm_value: val_norm,
            turn_id,
            revoked: false,
        };
        let slot = self.rels.entry((entity_norm.to_string(), rel)).or_default();
        if slot.first.is_none() {
            slot.first = Some(rec.clone());
        }
        slot.push_history(rec.clone());
        slot.current = Some(rec);
        self.metrics.writes += 1;
        *t_ops += 1;
    }

    fn revoke_rel(&mut self, entity_norm: &str, rel: RelId, turn_id: u32, t_ops: &mut u32) {
        if entity_norm.is_empty() {
            return;
        }
        if let Some(slot) = self.rels.get_mut(&(entity_norm.to_string(), rel)) {
            if let Some(cur) = &mut slot.current {
                if !cur.revoked {
                    let mut rev = cur.clone();
                    rev.revoked = true;
                    rev.turn_id = turn_id;
                    slot.push_history(rev.clone());
                    slot.current = Some(rev);
                    self.metrics.writes += 1;
                    *t_ops += 1;
                }
            }
        }
    }

    fn detach_link(&mut self, follower_norm: &str, t_ops: &mut u32) {
        self.metrics.reads += 1;
        *t_ops += 1;
        if let Some(prev_carrier) = self.carried_by.remove(follower_norm) {
            if let Some(list) = self.links.get_mut(&prev_carrier) {
                list.retain(|x| x != follower_norm);
                self.metrics.writes += 1;
                *t_ops += 1;
            }
        }
    }

    fn attach_link(&mut self, carrier_norm: &str, follower_norm: &str, turn_id: u32, t_ops: &mut u32) {
        if carrier_norm.is_empty() || follower_norm.is_empty() || carrier_norm == follower_norm {
            return;
        }
        self.track(carrier_norm);
        self.track(follower_norm);
        self.detach_link(follower_norm, t_ops);
        let list = self.links.entry(carrier_norm.to_string()).or_default();
        if !list.iter().any(|x| x == follower_norm) {
            if list.len() >= MAX_LINKS {
                self.overflow = true;
                return;
            }
            list.push(follower_norm.to_string());
        }
        self.carried_by.insert(follower_norm.to_string(), carrier_norm.to_string());
        self.metrics.writes += 1;
        *t_ops += 1;

        // Propagate carrier location to follower if carrier has a known location
        self.metrics.reads += 1;
        *t_ops += 1;
        if let Some(loc_val) = self.get_rel_now(carrier_norm, RelId::Location).map(|r| r.value.clone()) {
            self.write_rel(follower_norm, RelId::Location, &loc_val, turn_id, t_ops);
        }
    }

    fn evaluate_simple_cond(
        &self,
        cond: SimpleCond,
        frame: &ActionFrame,
        t_ops: &mut u32,
    ) -> Result<(), ContradictionAlert> {
        *t_ops += 1;
        match cond {
            SimpleCond::IntGe(slot, attr) => {
                let subj_raw = frame.slot_raw(slot).unwrap_or("");
                let subj_norm = norm_key(subj_raw);
                let amt = frame.amount.unwrap_or(0);
                if subj_norm.is_empty() {
                    return Err(ContradictionAlert {
                        turn: frame.turn_id,
                        kind: ContradictionKind::MissingSlot,
                        subject: slot.as_str().to_string(),
                        expected: format!(">= {}", amt),
                        observed: "vacío".to_string(),
                        needed_int: Some(amt),
                        available_int: None,
                        source_turns: Vec::new(),
                        message: format!("Falta entidad para verificar {}", attr.as_str()),
                    });
                }
                let avail = self.get_int(&subj_norm, attr);
                let turns = self.int_history_turns(&subj_norm, attr);
                if amt >= 0 && avail >= amt {
                    Ok(())
                } else {
                    let kind = match attr {
                        AttrId::Stock => ContradictionKind::InsufficientStock,
                        _ => ContradictionKind::InsufficientFunds,
                    };
                    let deficit = amt - avail;
                    let unit = if deficit == 1 { attr.unit_singular() } else { attr.unit_plural() };
                    Err(ContradictionAlert {
                        turn: frame.turn_id,
                        kind,
                        subject: subj_raw.to_string(),
                        expected: format!(">= {} {}", amt, attr.unit_plural()),
                        observed: format!("{} {}", avail, attr.unit_plural()),
                        needed_int: Some(amt),
                        available_int: Some(avail),
                        source_turns: turns,
                        message: format!(
                            "Contradicción ({}): {} tiene {} {} y faltan {} {} para cubrir {}.",
                            kind.as_str(),
                            subj_raw,
                            avail,
                            attr.unit_plural(),
                            deficit,
                            unit,
                            amt
                        ),
                    })
                }
            }
            SimpleCond::HasRel(slot, rel, expected_slot) => {
                let subj_raw = frame.slot_raw(slot).unwrap_or("");
                let subj_norm = norm_key(subj_raw);
                let exp_raw = frame.slot_raw(expected_slot).unwrap_or("");
                let exp_norm = norm_key(exp_raw);
                if subj_norm.is_empty() || exp_norm.is_empty() {
                    return Err(ContradictionAlert {
                        turn: frame.turn_id,
                        kind: ContradictionKind::MissingSlot,
                        subject: subj_raw.to_string(),
                        expected: exp_raw.to_string(),
                        observed: "vacío".to_string(),
                        needed_int: None,
                        available_int: None,
                        source_turns: Vec::new(),
                        message: format!("Faltan argumentos para verificar {}({})", rel.as_str(), subj_raw),
                    });
                }
                let cur = self.get_rel_now(&subj_norm, rel);
                if let Some(rec) = cur {
                    if rec.norm_value == exp_norm {
                        return Ok(());
                    }
                    let kind = match rel {
                        RelId::Holder => ContradictionKind::HolderMismatch,
                        RelId::Location => ContradictionKind::LocationConflict,
                        _ => ContradictionKind::OwnershipMismatch,
                    };
                    return Err(ContradictionAlert {
                        turn: frame.turn_id,
                        kind,
                        subject: subj_raw.to_string(),
                        expected: exp_raw.to_string(),
                        observed: rec.value.clone(),
                        needed_int: None,
                        available_int: None,
                        source_turns: vec![rec.turn_id],
                        message: format!(
                            "Contradicción ({}): {} de '{}' es '{}' (turno #{}), no '{}'.",
                            kind.as_str(),
                            rel.as_str(),
                            subj_raw,
                            rec.value,
                            rec.turn_id,
                            exp_raw
                        ),
                    });
                }
                let kind = match rel {
                    RelId::Holder => ContradictionKind::HolderMismatch,
                    RelId::Location => ContradictionKind::LocationConflict,
                    _ => ContradictionKind::OwnershipMismatch,
                };
                Err(ContradictionAlert {
                    turn: frame.turn_id,
                    kind,
                    subject: subj_raw.to_string(),
                    expected: exp_raw.to_string(),
                    observed: "ninguno".to_string(),
                    needed_int: None,
                    available_int: None,
                    source_turns: Vec::new(),
                    message: format!(
                        "Contradicción ({}): '{}' no tiene {} registrado como '{}'.",
                        kind.as_str(),
                        subj_raw,
                        rel.as_str(),
                        exp_raw
                    ),
                })
            }
            SimpleCond::NotSameLocationConflict(s1, s2) => {
                let a_norm = frame.slot_norm(s1).unwrap_or_default();
                let b_norm = frame.slot_norm(s2).unwrap_or_default();
                if let (Some(ra), Some(rb)) = (
                    self.get_rel_now(&a_norm, RelId::Location),
                    self.get_rel_now(&b_norm, RelId::Location),
                ) {
                    if ra.norm_value != rb.norm_value {
                        return Err(ContradictionAlert {
                            turn: frame.turn_id,
                            kind: ContradictionKind::LocationConflict,
                            subject: frame.slot_raw(s1).unwrap_or("").to_string(),
                            expected: rb.value.clone(),
                            observed: ra.value.clone(),
                            needed_int: None,
                            available_int: None,
                            source_turns: vec![ra.turn_id, rb.turn_id],
                            message: format!(
                                "Contradicción (LocationConflict): '{}' está en {} (turno #{}) y '{}' en {} (turno #{}).",
                                frame.slot_raw(s1).unwrap_or(""),
                                ra.value,
                                ra.turn_id,
                                frame.slot_raw(s2).unwrap_or(""),
                                rb.value,
                                rb.turn_id
                            ),
                        });
                    }
                }
                Ok(())
            }
        }
    }

    fn resolve_slot_ref(&self, r: SlotRef, frame: &ActionFrame, t_ops: &mut u32) -> Option<String> {
        match r {
            SlotRef::Direct(s) => frame.slot_raw(s).map(|x| x.to_string()),
            SlotRef::SnapshotRel(s, rel) => {
                *t_ops += 1;
                let n = frame.slot_norm(s)?;
                self.get_rel_now(&n, rel).map(|rec| rec.value.clone())
            }
        }
    }

    /// Execute a bounded micro-program (`len <= MAX_PROG_LEN = 4`) atomically with pre-step
    /// snapshot reads and transactional invariant guards (`0 FLOPs`, strictly O(1)).
    pub fn execute_program(&mut self, prog: &MicroProgram, frame: &ActionFrame) -> StepOutcome {
        let mut t_ops = 0u32;
        self.metrics.total_turns += 1;

        if prog.ops.is_empty() {
            if t_ops > self.metrics.max_ops_single_turn {
                self.metrics.max_ops_single_turn = t_ops;
            }
            return StepOutcome::Committed;
        }

        // Phase 1a: Evaluate ALL Guard preconditions against pre-step immutable state!
        for op in prog.ops.iter().take(MAX_PROG_LEN) {
            if let MicroOp::Guard(cond) = *op {
                self.metrics.guard_checks += 1;
                let res = match cond {
                    Cond::Single(c) => self.evaluate_simple_cond(c, frame, &mut t_ops),
                    Cond::Both(c1, c2) => self
                        .evaluate_simple_cond(c1, frame, &mut t_ops)
                        .and_then(|_| self.evaluate_simple_cond(c2, frame, &mut t_ops)),
                };
                if let Err(alert) = res {
                    if self.contradictions.len() >= MAX_CONTRADICTIONS {
                        self.contradictions.remove(0);
                    }
                    self.contradictions.push(alert.clone());
                    if t_ops > self.metrics.max_ops_single_turn {
                        self.metrics.max_ops_single_turn = t_ops;
                    }
                    self.metrics.sum_ops_all_turns += t_ops as u64;
                    return StepOutcome::Rejected(alert);
                }
            }
        }

        // Phase 1b: Pre-step snapshot reads for ALL Bind RHS values & net integer deltas!
        // Guarantees simultaneous swaps NEVER clobber and buyer==seller conserves balances!
        let mut staged_binds: Vec<(String, RelId, String)> = Vec::with_capacity(MAX_PROG_LEN);
        let mut staged_unbinds: Vec<(String, RelId)> = Vec::with_capacity(MAX_PROG_LEN);
        let mut staged_links: Vec<(String, String)> = Vec::with_capacity(MAX_PROG_LEN);
        let mut staged_unlinks: Vec<(String, String)> = Vec::with_capacity(MAX_PROG_LEN);
        let mut staged_ints: Vec<(String, AttrId, i64)> = Vec::with_capacity(MAX_PROG_LEN);

        for op in prog.ops.iter().take(MAX_PROG_LEN) {
            match *op {
                MicroOp::Guard(_) => {}
                MicroOp::Bind(lhs_slot, rel, rhs_ref) => {
                    if let (Some(lhs_norm), Some(rhs_raw)) = (
                        frame.slot_norm(lhs_slot),
                        self.resolve_slot_ref(rhs_ref, frame, &mut t_ops),
                    ) {
                        staged_binds.push((lhs_norm, rel, rhs_raw));
                    }
                }
                MicroOp::Unbind(slot, rel) => {
                    if let Some(n) = frame.slot_norm(slot) {
                        staged_unbinds.push((n, rel));
                    }
                }
                MicroOp::Link(carrier, follower) => {
                    if let (Some(c), Some(f)) = (frame.slot_norm(carrier), frame.slot_norm(follower)) {
                        staged_links.push((c, f));
                    }
                }
                MicroOp::Unlink(carrier, follower) => {
                    if let (Some(c), Some(f)) = (frame.slot_norm(carrier), frame.slot_norm(follower)) {
                        staged_unlinks.push((c, f));
                    }
                }
                MicroOp::AddInt(slot, attr, delta_expr) => {
                    if let Some(n) = frame.slot_norm(slot) {
                        let d = match delta_expr {
                            DeltaExpr::PosAmount => frame.amount.unwrap_or(0),
                            DeltaExpr::NegAmount => -frame.amount.unwrap_or(0),
                            DeltaExpr::IncOne => 1,
                            DeltaExpr::DecOne => -1,
                        };
                        if let Some(existing) = staged_ints.iter_mut().find(|(k, a, _)| *k == n && *a == attr) {
                            existing.2 = existing.2.saturating_add(d);
                        } else {
                            staged_ints.push((n, attr, d));
                        }
                    }
                }
            }
        }

        // Phase 2: Commit staged writes atomically!
        for (carrier_norm, follower_norm) in staged_unlinks {
            // ONLY detach and preserve location if follower is actually currently linked to carrier!
            let is_linked_here = self
                .carried_by
                .get(&follower_norm)
                .map(|c| c == &carrier_norm)
                .unwrap_or(false);
            if is_linked_here {
                if self.get_rel_now(&follower_norm, RelId::Location).is_none() {
                    if let Some(loc_val) = self.get_rel_now(&carrier_norm, RelId::Location).map(|r| r.value.clone()) {
                        self.write_rel(&follower_norm, RelId::Location, &loc_val, frame.turn_id, &mut t_ops);
                    }
                }
                self.detach_link(&follower_norm, &mut t_ops);
            }
        }

        for (lhs_norm, rel, rhs_raw) in staged_binds {
            self.write_rel(&lhs_norm, rel, &rhs_raw, frame.turn_id, &mut t_ops);
            if rel == RelId::Owner {
                // Ownership change synchronizes physical Holder and clears prior Lender loan
                self.write_rel(&lhs_norm, RelId::Holder, &rhs_raw, frame.turn_id, &mut t_ops);
                self.revoke_rel(&lhs_norm, RelId::Lender, frame.turn_id, &mut t_ops);
            } else if rel == RelId::Location {
                // Propagate actor location to all linked followers (bounded <= MAX_LINKS)
                self.metrics.reads += 1;
                t_ops += 1;
                let followers: Vec<String> = self
                    .links
                    .get(&lhs_norm)
                    .map(|v| v.iter().take(MAX_LINKS).cloned().collect())
                    .unwrap_or_default();
                for f_norm in followers {
                    self.metrics.follower_hops += 1;
                    self.write_rel(&f_norm, RelId::Location, &rhs_raw, frame.turn_id, &mut t_ops);
                }
            }
        }

        for (target_norm, rel) in staged_unbinds {
            self.revoke_rel(&target_norm, rel, frame.turn_id, &mut t_ops);
            if rel == RelId::Owner {
                self.revoke_rel(&target_norm, RelId::Holder, frame.turn_id, &mut t_ops);
                self.revoke_rel(&target_norm, RelId::Lender, frame.turn_id, &mut t_ops);
            }
        }

        for (carrier_norm, follower_norm) in staged_links {
            self.attach_link(&carrier_norm, &follower_norm, frame.turn_id, &mut t_ops);
        }

        for (ent_norm, attr, net_delta) in staged_ints {
            self.track(&ent_norm);
            self.metrics.reads += 1;
            t_ops += 1;
            let st = self.ints.entry((ent_norm, attr)).or_default();
            st.current = st.current.saturating_add(net_delta);
            st.last_turn = frame.turn_id;
            st.initialized = true;
            st.push_history(IntRecord {
                value: st.current,
                turn_id: frame.turn_id,
            });
            self.metrics.writes += 1;
            t_ops += 1;
        }

        if t_ops > self.metrics.max_ops_single_turn {
            self.metrics.max_ops_single_turn = t_ops;
        }
        self.metrics.sum_ops_all_turns += t_ops as u64;
        StepOutcome::Committed
    }

    pub fn query(&self, q: &Query10) -> QueryAnswer10 {
        match q {
            Query10::Rel { entity, rel, kind } => {
                let e_norm = norm_key(entity);
                match kind {
                    RelQueryKind::Now => match self.get_rel_now(&e_norm, *rel) {
                        Some(r) => QueryAnswer10 {
                            val: QueryVal::Entity(r.value.clone()),
                            turn_id: r.turn_id,
                            provenance: "current_rel",
                        },
                        None => QueryAnswer10 {
                            val: QueryVal::None,
                            turn_id: self
                                .rels
                                .get(&(e_norm, *rel))
                                .and_then(|s| s.current.as_ref())
                                .map(|r| r.turn_id)
                                .unwrap_or(0),
                            provenance: "absent_or_revoked",
                        },
                    },
                    RelQueryKind::First => match self.rels.get(&(e_norm, *rel)).and_then(|s| s.first.as_ref()) {
                        Some(r) => QueryAnswer10 {
                            val: QueryVal::Entity(r.value.clone()),
                            turn_id: r.turn_id,
                            provenance: "first_rel",
                        },
                        None => QueryAnswer10 {
                            val: QueryVal::None,
                            turn_id: 0,
                            provenance: "no_first",
                        },
                    },
                }
            }
            Query10::IntAttr { entity, attr } => {
                let e_norm = norm_key(entity);
                match self.get_int_state(&e_norm, *attr) {
                    Some(st) => QueryAnswer10 {
                        val: QueryVal::Int(st.current),
                        turn_id: st.last_turn,
                        provenance: "current_int",
                    },
                    None => QueryAnswer10 {
                        val: QueryVal::None,
                        turn_id: 0,
                        provenance: "uninitialized_int",
                    },
                }
            }
            Query10::HasContradiction => {
                let has = !self.contradictions.is_empty();
                let turn_id = self.contradictions.last().map(|c| c.turn).unwrap_or(0);
                QueryAnswer10 {
                    val: QueryVal::Bool(has),
                    turn_id,
                    provenance: if has { "contradiction_logged" } else { "consistent" },
                }
            }
        }
    }

    /// Strictly O(1) bounded affected-entity clone for non-mutating counterfactual simulation!
    /// Copies ONLY the seed entities (`<= 24`) and their bounded 1-hop owners/holders/links (`<= MAX_LINKS`).
    pub fn extract_bounded_slice(&self, seed_norms: &[String]) -> WorldState10 {
        let mut slice = WorldState10::new();
        let mut frontier: BTreeSet<String> = BTreeSet::new();

        for s in seed_norms.iter().take(24) {
            if !s.is_empty() {
                frontier.insert(s.clone());
            }
        }

        // 1-hop expansion: owners/holders/lenders/locations and linked followers (all O(1) capped!)
        let initial: Vec<String> = frontier.iter().cloned().collect();
        for ent in &initial {
            for rel in [RelId::Owner, RelId::Holder, RelId::Lender, RelId::Location] {
                if let Some(rec) = self.get_rel_now(ent, rel) {
                    frontier.insert(rec.norm_value.clone());
                }
            }
            if let Some(foll) = self.links.get(ent) {
                for f in foll.iter().take(MAX_LINKS) {
                    frontier.insert(f.clone());
                }
            }
            if let Some(carrier) = self.carried_by.get(ent) {
                frontier.insert(carrier.clone());
            }
        }

        for ent in &frontier {
            if self.tracked_entities.contains(ent) {
                slice.tracked_entities.insert(ent.clone());
            }
            for rel in [RelId::Owner, RelId::Holder, RelId::Lender, RelId::Location] {
                let key = (ent.clone(), rel);
                if let Some(st) = self.rels.get(&key) {
                    slice.rels.insert(key, st.clone());
                }
            }
            for attr in [AttrId::Saldo, AttrId::Stock, AttrId::Edad, AttrId::Hora] {
                let key = (ent.clone(), attr);
                if let Some(st) = self.ints.get(&key) {
                    slice.ints.insert(key, st.clone());
                }
            }
            if let Some(foll) = self.links.get(ent) {
                slice.links.insert(ent.clone(), foll.iter().take(MAX_LINKS).cloned().collect());
            }
            if let Some(carrier) = self.carried_by.get(ent) {
                slice.carried_by.insert(ent.clone(), carrier.clone());
            }
        }
        slice
    }
}

// ============================================================================
// Entity-Relevance Gated Bounded Program Committee (`<= MAX_HYPOTHESES = 8`)
// ============================================================================

#[derive(Clone, Debug)]
pub struct ProgramHypothesis {
    pub id: u32,
    pub world: WorldState10,
    pub bindings: Vec<(String, MicroProgram)>,
}

impl ProgramHypothesis {
    pub fn lookup(&self, sig: &str) -> Option<&MicroProgram> {
        self.bindings.iter().find(|(k, _)| k == sig).map(|(_, p)| p)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IgnoredDistractor10 {
    pub turn_id: u32,
    pub pred_sig: String,
    pub args: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnseenOutcome10 {
    Branched,
    DistractorIgnored,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CommitteeDecision10 {
    /// Unanimous consensus across complete committee (`0` errors when true program is in committee!)
    Answer(QueryAnswer10),
    /// Committee disagrees -> emit minimal Spanish clarifying question!
    Clarify {
        predicate: Option<String>,
        candidates: Vec<String>,
        question: String,
    },
    /// Hypothesis cap exceeded or overflow -> honest abstention!
    AbstainIncomplete {
        reason: String,
    },
}

/// Strictly bounded (`<= MAX_HYPOTHESES = 8`) Active Doubt Committee over Micro-Programs,
/// equipped with ALANA 0.8's O(1) Entity-Relevance Gate for long distractors!
#[derive(Clone, Debug)]
pub struct ProgramCommittee {
    pub hypotheses: Vec<ProgramHypothesis>,
    pub search_incomplete: bool,
    pub next_id: u32,
    pub branched_preds: Vec<String>,
    pub audit_notes: Vec<IgnoredDistractor10>,
    pub distractors_gated: u32,
    pub gate_checks: u32,
}

impl Default for ProgramCommittee {
    fn default() -> Self {
        Self::new()
    }
}

impl ProgramCommittee {
    pub fn new() -> Self {
        Self {
            hypotheses: vec![ProgramHypothesis {
                id: 0,
                world: WorldState10::new(),
                bindings: Vec::new(),
            }],
            search_incomplete: false,
            next_id: 1,
            branched_preds: Vec::new(),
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

    pub fn step_known(&mut self, prog: &MicroProgram, frame: &ActionFrame) -> Vec<StepOutcome> {
        let mut outs = Vec::with_capacity(self.hypotheses.len());
        for h in self.hypotheses.iter_mut() {
            outs.push(h.world.execute_program(prog, frame));
        }
        outs
    }

    /// Provable O(1) Entity-Relevance Gate: checks if ANY frame entity or content token touches
    /// any tracked entity in any live hypothesis.
    pub fn touches_tracked(&mut self, frame: &ActionFrame, extra_norms: &[String]) -> bool {
        self.gate_checks += 1;
        for norm in frame.all_entity_norms() {
            for h in &self.hypotheses {
                if h.world.is_tracked(&norm) {
                    return true;
                }
            }
        }
        for norm in extra_norms {
            if norm.is_empty() {
                continue;
            }
            for h in &self.hypotheses {
                if h.world.is_tracked(norm) {
                    return true;
                }
            }
        }
        false
    }

    pub fn step_unseen_gated(
        &mut self,
        pred_sig: &str,
        frame: &ActionFrame,
        candidate_progs: &[MicroProgram],
        extra_norms: &[String],
    ) -> UnseenOutcome10 {
        if !self.touches_tracked(frame, extra_norms) {
            self.distractors_gated += 1;
            if self.audit_notes.len() >= MAX_AUDIT_NOTES {
                self.audit_notes.remove(0);
            }
            self.audit_notes.push(IgnoredDistractor10 {
                turn_id: frame.turn_id,
                pred_sig: pred_sig.to_string(),
                args: extra_norms.iter().take(4).cloned().collect(),
            });
            for h in self.hypotheses.iter_mut() {
                h.world.metrics.total_turns += 1;
                if h.world.metrics.max_ops_single_turn == 0 {
                    h.world.metrics.max_ops_single_turn = 1;
                }
                h.world.metrics.sum_ops_all_turns += 1;
            }
            return UnseenOutcome10::DistractorIgnored;
        }
        self.step_unseen(pred_sig, frame, candidate_progs);
        UnseenOutcome10::Branched
    }

    pub fn step_unseen(&mut self, pred_sig: &str, frame: &ActionFrame, candidate_progs: &[MicroProgram]) {
        if !self.branched_preds.iter().any(|p| p == pred_sig) {
            self.branched_preds.push(pred_sig.to_string());
        }
        let mut next = Vec::with_capacity(MAX_HYPOTHESES);
        for h in self.hypotheses.drain(..) {
            if let Some(bound) = h.lookup(pred_sig).cloned() {
                let mut child = h;
                child.world.execute_program(&bound, frame);
                next.push(child);
            } else {
                for prog in candidate_progs {
                    if next.len() >= MAX_HYPOTHESES {
                        self.search_incomplete = true;
                        break;
                    }
                    let mut child = h.clone();
                    child.id = self.next_id;
                    self.next_id += 1;
                    child.bindings.push((pred_sig.to_string(), prog.clone()));
                    child.world.execute_program(prog, frame);
                    next.push(child);
                }
            }
        }
        if next.is_empty() {
            self.search_incomplete = true;
        }
        self.hypotheses = next;
    }

    pub fn query(&self, q: &Query10) -> CommitteeDecision10 {
        if self.search_incomplete || self.hypotheses.is_empty() {
            return CommitteeDecision10::AbstainIncomplete {
                reason: format!("Búsqueda de programas incompleta (> {} hipótesis).", MAX_HYPOTHESES),
            };
        }
        if self.hypotheses.iter().any(|h| h.world.overflow) {
            return CommitteeDecision10::AbstainIncomplete {
                reason: format!("Límite de enlaces ({}) superado.", MAX_LINKS),
            };
        }
        let answers: Vec<QueryAnswer10> = self.hypotheses.iter().map(|h| h.world.query(q)).collect();
        let first = &answers[0];
        let unanimous = answers.iter().all(|a| a.val.norm_eq(&first.val));
        if unanimous {
            return CommitteeDecision10::Answer(first.clone());
        }
        let mut cands: Vec<String> = Vec::new();
        for a in &answers {
            let d = a.val.display();
            if !cands.iter().any(|c| norm_key(c) == norm_key(&d)) {
                cands.push(d);
            }
        }
        let target_pred = self.branched_preds.first().cloned();
        let subject = match q {
            Query10::Rel { entity, rel, .. } => format!("{} ({})", entity, rel.as_str()),
            Query10::IntAttr { entity, attr } => format!("{} ({})", entity, attr.as_str()),
            Query10::HasContradiction => "contradicción".to_string(),
        };
        let q_text = if let Some(ref p) = target_pred {
            format!(
                "El verbo inédito '{}' admite programas incompatibles para {}: [{}]. ¿Cuál es el valor correcto?",
                p,
                subject,
                cands.join(" | ")
            )
        } else {
            format!(
                "Programas candidatos en conflicto para {}: [{}]. ¿Cuál es el valor correcto?",
                subject,
                cands.join(" | ")
            )
        };
        CommitteeDecision10::Clarify {
            predicate: target_pred,
            candidates: cands,
            question: q_text,
        }
    }

    /// Prune hypotheses inconsistent with an observed clarifying answer!
    pub fn revise_from_answer(&mut self, probe: &Query10, observed: &QueryVal) -> usize {
        self.hypotheses.retain(|h| h.world.query(probe).val.norm_eq(observed));
        self.hypotheses.len()
    }

    pub fn surviving_programs(&self, pred_sig: &str) -> Vec<MicroProgram> {
        let mut out = Vec::new();
        for h in &self.hypotheses {
            if let Some(p) = h.lookup(pred_sig) {
                if !out.contains(p) {
                    out.push(p.clone());
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_buy_prog() -> MicroProgram {
        MicroProgram::new(vec![
            MicroOp::Guard(Cond::Both(
                SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo),
                SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor2),
            )),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor1)),
            MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
            MicroOp::AddInt(Slot::Actor2, AttrId::Saldo, DeltaExpr::PosAmount),
        ])
    }

    fn mk_swap_prog() -> MicroProgram {
        MicroProgram::new(vec![
            MicroOp::Guard(Cond::Both(
                SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor1),
                SimpleCond::HasRel(Slot::Item2, RelId::Owner, Slot::Actor2),
            )),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::SnapshotRel(Slot::Item2, RelId::Owner)),
            MicroOp::Bind(Slot::Item2, RelId::Owner, SlotRef::SnapshotRel(Slot::Item1, RelId::Owner)),
        ])
    }

    #[test]
    fn test_atomic_swap_involution_and_no_clobber() {
        let mut w = WorldState10::new();
        let bind_own = MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]);
        w.execute_program(
            &bind_own,
            &ActionFrame {
                turn_id: 1,
                pred_verb: "tiene".into(),
                unit_word: None,
                actor1: Some("Ana".into()),
                actor2: None,
                item1: Some("libro".into()),
                item2: None,
                location: None,
                amount: None,
                has_neg: false,
            },
        );
        w.execute_program(
            &bind_own,
            &ActionFrame {
                turn_id: 2,
                pred_verb: "tiene".into(),
                unit_word: None,
                actor1: Some("Eva".into()),
                actor2: None,
                item1: Some("llave".into()),
                item2: None,
                location: None,
                amount: None,
                has_neg: false,
            },
        );

        let swap = mk_swap_prog();
        let f1 = ActionFrame {
            turn_id: 3,
            pred_verb: "intercambia".into(),
            unit_word: None,
            actor1: Some("Ana".into()),
            actor2: Some("Eva".into()),
            item1: Some("libro".into()),
            item2: Some("llave".into()),
            location: None,
            amount: None,
            has_neg: false,
        };
        assert_eq!(w.execute_program(&swap, &f1), StepOutcome::Committed);
        assert_eq!(w.get_rel_now("libro", RelId::Owner).unwrap().norm_value, "eva");
        assert_eq!(w.get_rel_now("llave", RelId::Owner).unwrap().norm_value, "ana");

        // Second swap reverses back to original owners!
        let f2 = ActionFrame {
            turn_id: 4,
            pred_verb: "intercambia".into(),
            unit_word: None,
            actor1: Some("Eva".into()),
            actor2: Some("Ana".into()),
            item1: Some("libro".into()),
            item2: Some("llave".into()),
            location: None,
            amount: None,
            has_neg: false,
        };
        assert_eq!(w.execute_program(&swap, &f2), StepOutcome::Committed);
        assert_eq!(w.get_rel_now("libro", RelId::Owner).unwrap().norm_value, "ana");
        assert_eq!(w.get_rel_now("llave", RelId::Owner).unwrap().norm_value, "eva");
    }

    #[test]
    fn test_purchase_conservation_and_guard_rejection() {
        let mut w = WorldState10::new();
        let init_saldo = MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Saldo,
            DeltaExpr::PosAmount,
        )]);
        let bind_own = MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]);
        w.execute_program(
            &init_saldo,
            &ActionFrame {
                turn_id: 1, pred_verb: "tiene".into(), unit_word: Some("euros".into()),
                actor1: Some("Ana".into()), actor2: None, item1: None, item2: None,
                location: None, amount: Some(20), has_neg: false,
            },
        );
        w.execute_program(
            &init_saldo,
            &ActionFrame {
                turn_id: 2, pred_verb: "tiene".into(), unit_word: Some("euros".into()),
                actor1: Some("Luis".into()), actor2: None, item1: None, item2: None,
                location: None, amount: Some(10), has_neg: false,
            },
        );
        w.execute_program(
            &bind_own,
            &ActionFrame {
                turn_id: 3, pred_verb: "tiene".into(), unit_word: None,
                actor1: Some("Luis".into()), actor2: None, item1: Some("libro".into()),
                item2: None, location: None, amount: None, has_neg: false,
            },
        );

        let buy = mk_buy_prog();
        // Impossible purchase: Ana tries to pay 50 euros (has 20) -> Rejected, state preserved!
        let bad_buy = ActionFrame {
            turn_id: 4, pred_verb: "compra".into(), unit_word: Some("euros".into()),
            actor1: Some("Ana".into()), actor2: Some("Luis".into()), item1: Some("libro".into()),
            item2: None, location: None, amount: Some(50), has_neg: false,
        };
        let out_bad = w.execute_program(&buy, &bad_buy);
        assert!(matches!(
            out_bad,
            StepOutcome::Rejected(ref a) if a.kind == ContradictionKind::InsufficientFunds
        ));
        assert_eq!(w.get_int("ana", AttrId::Saldo), 20);
        assert_eq!(w.get_int("luis", AttrId::Saldo), 10);
        assert_eq!(w.get_rel_now("libro", RelId::Owner).unwrap().norm_value, "luis");

        // Valid purchase: Ana buys for 15 euros -> Committed & total money conserved (20+10 == 5+25 == 30)
        let ok_buy = ActionFrame {
            turn_id: 5, pred_verb: "compra".into(), unit_word: Some("euros".into()),
            actor1: Some("Ana".into()), actor2: Some("Luis".into()), item1: Some("libro".into()),
            item2: None, location: None, amount: Some(15), has_neg: false,
        };
        assert_eq!(w.execute_program(&buy, &ok_buy), StepOutcome::Committed);
        assert_eq!(w.get_int("ana", AttrId::Saldo), 5);
        assert_eq!(w.get_int("luis", AttrId::Saldo), 25);
        assert_eq!(w.get_int("ana", AttrId::Saldo) + w.get_int("luis", AttrId::Saldo), 30);
        assert_eq!(w.get_rel_now("libro", RelId::Owner).unwrap().norm_value, "ana");
    }

    #[test]
    fn test_lend_and_return_distinguishes_owner_vs_holder() {
        let mut w = WorldState10::new();
        let bind_own = MicroProgram::new(vec![MicroOp::Bind(
            Slot::Item1,
            RelId::Owner,
            SlotRef::Direct(Slot::Actor1),
        )]);
        let lend = MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::HasRel(Slot::Item1, RelId::Owner, Slot::Actor1))),
            MicroOp::Bind(Slot::Item1, RelId::Holder, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Bind(Slot::Item1, RelId::Lender, SlotRef::Direct(Slot::Actor1)),
        ]);
        let ret = MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::HasRel(Slot::Item1, RelId::Holder, Slot::Actor1))),
            MicroOp::Bind(Slot::Item1, RelId::Holder, SlotRef::Direct(Slot::Actor2)),
            MicroOp::Unbind(Slot::Item1, RelId::Lender),
        ]);

        w.execute_program(
            &bind_own,
            &ActionFrame {
                turn_id: 1, pred_verb: "tiene".into(), unit_word: None,
                actor1: Some("Ana".into()), actor2: None, item1: Some("libro".into()),
                item2: None, location: None, amount: None, has_neg: false,
            },
        );
        assert_eq!(
            w.execute_program(
                &lend,
                &ActionFrame {
                    turn_id: 2, pred_verb: "presta".into(), unit_word: None,
                    actor1: Some("Ana".into()), actor2: Some("Luis".into()), item1: Some("libro".into()),
                    item2: None, location: None, amount: None, has_neg: false,
                }
            ),
            StepOutcome::Committed
        );
        assert_eq!(w.get_rel_now("libro", RelId::Owner).unwrap().norm_value, "ana");
        assert_eq!(w.get_rel_now("libro", RelId::Holder).unwrap().norm_value, "luis");
        assert_eq!(w.get_rel_now("libro", RelId::Lender).unwrap().norm_value, "ana");

        assert_eq!(
            w.execute_program(
                &ret,
                &ActionFrame {
                    turn_id: 3, pred_verb: "devuelve".into(), unit_word: None,
                    actor1: Some("Luis".into()), actor2: Some("Ana".into()), item1: Some("libro".into()),
                    item2: None, location: None, amount: None, has_neg: false,
                }
            ),
            StepOutcome::Committed
        );
        assert_eq!(w.get_rel_now("libro", RelId::Owner).unwrap().norm_value, "ana");
        assert_eq!(w.get_rel_now("libro", RelId::Holder).unwrap().norm_value, "ana");
        assert!(w.get_rel_now("libro", RelId::Lender).is_none());
    }

    #[test]
    fn test_location_conflict_guard_and_first_history() {
        let mut w = WorldState10::new();
        let set_loc = MicroProgram::new(vec![MicroOp::Bind(
            Slot::Actor1,
            RelId::Location,
            SlotRef::Direct(Slot::Location),
        )]);
        let dec_one = MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Edad,
            DeltaExpr::DecOne,
        )]);
        let guarded_same_loc = MicroProgram::new(vec![
            MicroOp::Guard(Cond::Single(SimpleCond::NotSameLocationConflict(
                Slot::Actor1,
                Slot::Actor2,
            ))),
            MicroOp::Bind(Slot::Item1, RelId::Owner, SlotRef::Direct(Slot::Actor2)),
        ]);

        w.execute_program(
            &set_loc,
            &ActionFrame {
                turn_id: 1, pred_verb: "esta".into(), unit_word: None,
                actor1: Some("Ana".into()), actor2: None, item1: None, item2: None,
                location: Some("cocina".into()), amount: None, has_neg: false,
            },
        );
        w.execute_program(
            &set_loc,
            &ActionFrame {
                turn_id: 2, pred_verb: "va".into(), unit_word: None,
                actor1: Some("Ana".into()), actor2: None, item1: None, item2: None,
                location: Some("jardín".into()), amount: None, has_neg: false,
            },
        );
        w.execute_program(
            &set_loc,
            &ActionFrame {
                turn_id: 3, pred_verb: "esta".into(), unit_word: None,
                actor1: Some("Luis".into()), actor2: None, item1: None, item2: None,
                location: Some("patio".into()), amount: None, has_neg: false,
            },
        );
        // First history preserved as cocina while Now is jardín
        assert_eq!(
            w.query(&Query10::Rel { entity: "Ana".into(), rel: RelId::Location, kind: RelQueryKind::First }).val,
            QueryVal::Entity("cocina".into())
        );
        // Location conflict rejected when Ana (jardín) != Luis (patio)
        let res = w.execute_program(
            &guarded_same_loc,
            &ActionFrame {
                turn_id: 4, pred_verb: "entrega".into(), unit_word: None,
                actor1: Some("Ana".into()), actor2: Some("Luis".into()), item1: Some("llave".into()),
                item2: None, location: None, amount: None, has_neg: false,
            },
        );
        assert!(matches!(
            res,
            StepOutcome::Rejected(ref a) if a.kind == ContradictionKind::LocationConflict
        ));
        w.execute_program(
            &dec_one,
            &ActionFrame {
                turn_id: 5, pred_verb: "resta".into(), unit_word: None,
                actor1: Some("Ana".into()), actor2: None, item1: None, item2: None,
                location: None, amount: None, has_neg: false,
            },
        );
        assert_eq!(w.get_int("ana", AttrId::Edad), -1);
    }

    #[test]
    fn test_program_committee_unanimous_soundness_and_incomplete_guard() {
        let mut comm = ProgramCommittee::new();
        let set_saldo = MicroProgram::new(vec![MicroOp::AddInt(
            Slot::Actor1,
            AttrId::Saldo,
            DeltaExpr::PosAmount,
        )]);
        comm.step_known(
            &set_saldo,
            &ActionFrame {
                turn_id: 1, pred_verb: "tiene".into(), unit_word: Some("euros".into()),
                actor1: Some("Ana".into()), actor2: None, item1: None, item2: None,
                location: None, amount: Some(40), has_neg: false,
            },
        );
        comm.step_known(
            &set_saldo,
            &ActionFrame {
                turn_id: 2, pred_verb: "tiene".into(), unit_word: Some("euros".into()),
                actor1: Some("Luis".into()), actor2: None, item1: None, item2: None,
                location: None, amount: Some(25), has_neg: false,
            },
        );

        let unseen_fr = ActionFrame {
            turn_id: 3, pred_verb: "desembolso".into(), unit_word: Some("euros".into()),
            actor1: Some("Ana".into()), actor2: None, item1: None, item2: None,
            location: None, amount: Some(12), has_neg: false,
        };
        let cands = vec![
            MicroProgram::skip(),
            MicroProgram::new(vec![
                MicroOp::Guard(Cond::Single(SimpleCond::IntGe(Slot::Actor1, AttrId::Saldo))),
                MicroOp::AddInt(Slot::Actor1, AttrId::Saldo, DeltaExpr::NegAmount),
            ]),
            MicroProgram::new(vec![MicroOp::AddInt(
                Slot::Actor1,
                AttrId::Saldo,
                DeltaExpr::PosAmount,
            )]),
        ];
        assert_eq!(
            comm.step_unseen_gated("desembolso|a1n", &unseen_fr, &cands, &["ana".into()]),
            UnseenOutcome10::Branched
        );
        // Unaffected entity Luis is answered unanimously with 0 errors!
        assert_eq!(
            comm.query(&Query10::IntAttr { entity: "Luis".into(), attr: AttrId::Saldo }),
            CommitteeDecision10::Answer(QueryAnswer10 {
                val: QueryVal::Int(25),
                turn_id: 2,
                provenance: "current_int",
            })
        );
        // Affected entity Ana triggers Clarify (0 errors!)
        let q_ana = Query10::IntAttr { entity: "Ana".into(), attr: AttrId::Saldo };
        assert!(matches!(comm.query(&q_ana), CommitteeDecision10::Clarify { .. }));
        // 1 clarifying turn prunes to the unique true program!
        assert_eq!(comm.revise_from_answer(&q_ana, &QueryVal::Int(28)), 1);
        assert_eq!(comm.surviving_programs("desembolso|a1n").len(), 1);
    }
}
