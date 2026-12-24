/-!
  ALANA 0.8 — Standalone Formal Verification in Lean 4.36.0 (Zero Mathlib, 0 sorryAx).
  Certifies 6 concrete architectural invariants:
  1. `entityGatePreservesTracked`: gating an irrelevant distractor event preserves all tracked-entity queries identically.
  2. `copyGateExactEmission`: the verified copy/citation gate emits the exact supported fact bytes & citation without mutation.
  3. `revokedNeverAsserted`: revoked / absent / modal-only status strictly forces `honestAbstain` (never `groundedCopyCite`).
  4. `incompleteBlocksAssertion`: `searchIncomplete = true` strictly forces `honestAbstain` and blocks `groundedCopyCite`.
  5. `segmentChannelCausalNonLeakage`: completed-segment context at position `t` is invariant to any modification of bytes `>= t`.
  6. `coupledPipelineLinearWork`: end-to-end work across `L` turns under bounded gate/followers/hypotheses/copy-length is `<= L * C` (strictly O(L)).
-/

namespace Alana08

-- ============================================================================
-- 1. Entity-Relevance Gate Invariant (`entityGatePreservesTracked`)
-- ============================================================================

inductive WorldOp where
  | setFact
  | transfer
  | moveFollow
  | pickUp
  | dropFreeze
  | negateRevoke
  | retroCorrect
  | tentativeModal
  | skip
  deriving DecidableEq, Repr

structure Event where
  op   : WorldOp
  arg1 : Nat
  arg2 : Nat
  arg3 : Option Nat
  deriving DecidableEq, Repr

structure World where
  slots     : Nat → Option Nat
  pos       : Nat → Option Nat
  owner     : Nat → Option Nat
  histFirst : Nat → Option Nat
  revoked   : Nat → Bool
  tracked   : Nat → Bool

def touchesTracked (tracked : Nat → Bool) (ev : Event) : Bool :=
  tracked ev.arg1 || tracked ev.arg2 ||
    match ev.arg3 with
    | some a3 => tracked a3
    | none    => false

/-- Tracking closure invariant: any carried object's holder is tracked. -/
def TrackedClosed (w : World) : Prop :=
  ∀ o h, w.owner o = some h → w.tracked h = true

def applyEvent (w : World) (ev : Event) : World :=
  match ev.op with
  | WorldOp.skip => w
  | WorldOp.setFact =>
    { w with
      slots     := fun k => if k == ev.arg1 then some ev.arg2 else w.slots k
    , histFirst := fun k =>
        if k == ev.arg1 then
          match w.histFirst ev.arg1 with
          | some f => some f
          | none   => some ev.arg2
        else w.histFirst k
    , revoked   := fun k => if k == ev.arg1 then false else w.revoked k }
  | WorldOp.transfer =>
    let obj := match ev.arg3 with | some _ => ev.arg2 | none => ev.arg1
    let recip := match ev.arg3 with | some r => r     | none => ev.arg2
    { w with
      owner := fun k => if k == obj then some recip else w.owner k
    , slots := fun k => if k == obj then some recip else w.slots k }
  | WorldOp.moveFollow =>
    { w with
      pos := fun k =>
        if (k == ev.arg1) || (w.owner k == some ev.arg1) then some ev.arg2 else w.pos k }
  | WorldOp.pickUp =>
    { w with
      owner := fun k => if k == ev.arg2 then some ev.arg1 else w.owner k
    , pos   := fun k => if k == ev.arg2 then w.pos ev.arg1 else w.pos k }
  | WorldOp.dropFreeze =>
    { w with
      owner := fun k => if (k == ev.arg2) && (w.owner k == some ev.arg1) then none else w.owner k }
  | WorldOp.negateRevoke =>
    { w with
      slots   := fun k => if k == ev.arg1 then none else w.slots k
    , revoked := fun k => if k == ev.arg1 then true else w.revoked k }
  | WorldOp.retroCorrect =>
    { w with
      histFirst := fun k => if k == ev.arg1 then some ev.arg2 else w.histFirst k }
  | WorldOp.tentativeModal => w

/-- Entity-Relevance Gated step: skips irrelevant unseen-predicate distractors touching no tracked entity. -/
def applyGated (w : World) (ev : Event) : World :=
  if touchesTracked w.tracked ev then applyEvent w ev else w

/-- Theorem 1: Gating an irrelevant distractor event preserves EVERY tracked-entity query identically
    (identical both to `applyEvent w ev` and to the pre-event world `w`). -/
theorem entityGatePreservesTracked (w : World) (ev : Event) (k : Nat)
    (hClosed : TrackedClosed w)
    (hIrrel  : touchesTracked w.tracked ev = false)
    (hTrack  : w.tracked k = true) :
    let wg := applyGated w ev
    let wa := applyEvent w ev
    wg.slots k = wa.slots k ∧
    wg.pos k = wa.pos k ∧
    wg.owner k = wa.owner k ∧
    wg.histFirst k = wa.histFirst k ∧
    wg.revoked k = wa.revoked k := by
  have h1 : w.tracked ev.arg1 = false := by
    unfold touchesTracked at hIrrel
    cases h : w.tracked ev.arg1 <;> simp [h] at hIrrel ⊢
  have h2 : w.tracked ev.arg2 = false := by
    unfold touchesTracked at hIrrel
    cases h : w.tracked ev.arg2 <;> simp [h1, h] at hIrrel ⊢
  have hne1 : k ≠ ev.arg1 := by
    intro heq
    subst heq
    rw [hTrack] at h1
    contradiction
  have hne2 : k ≠ ev.arg2 := by
    intro heq
    subst heq
    rw [hTrack] at h2
    contradiction
  have hnotOwn : w.owner k ≠ some ev.arg1 := by
    intro heq
    have ht := hClosed k ev.arg1 heq
    rw [ht] at h1
    contradiction
  simp only [applyGated, hIrrel, Bool.false_eq_true, ↓reduceIte]
  cases hop : ev.op with
  | skip => simp [applyEvent, hop]
  | setFact => simp [applyEvent, hop, hne1]
  | transfer =>
    cases h3 : ev.arg3 with
    | none => simp [applyEvent, hop, h3, hne1]
    | some r => simp [applyEvent, hop, h3, hne2]
  | moveFollow => simp [applyEvent, hop, hne1, hnotOwn]
  | pickUp => simp [applyEvent, hop, hne2]
  | dropFreeze => simp [applyEvent, hop, hne2]
  | negateRevoke => simp [applyEvent, hop, hne1]
  | retroCorrect => simp [applyEvent, hop, hne1]
  | tentativeModal => simp [applyEvent, hop]

-- ============================================================================
-- 2. Verified Copy/Citation Gate (`copyGateExactEmission`)
-- ============================================================================

def emitCopyCite (lead val cite suffix : List UInt8) : List UInt8 :=
  lead ++ val ++ cite ++ suffix

def sliceBytes (xs : List UInt8) (start len : Nat) : List UInt8 :=
  (xs.drop start).take len

/-- Theorem 2: The deterministic Copy/Citation Gate emits the exact verified fact bytes and
    exact citation bytes at deterministic offsets with zero mutation. -/
theorem copyGateExactEmission (lead val cite suffix : List UInt8) :
    sliceBytes (emitCopyCite lead val cite suffix) lead.length val.length = val ∧
    sliceBytes (emitCopyCite lead val cite suffix) (lead.length + val.length) cite.length = cite := by
  constructor
  · unfold sliceBytes emitCopyCite
    have hAssoc : lead ++ val ++ cite ++ suffix = lead ++ (val ++ (cite ++ suffix)) := by
      simp [List.append_assoc]
    rw [hAssoc, List.drop_left, List.take_left]
  · unfold sliceBytes emitCopyCite
    have hAssoc : lead ++ val ++ cite ++ suffix = (lead ++ val) ++ (cite ++ suffix) := by
      simp [List.append_assoc]
    rw [hAssoc]
    have hLen : lead.length + val.length = (lead ++ val).length := by simp
    rw [hLen, List.drop_left, List.take_left]

-- ============================================================================
-- 3 & 4. Factual Controller Safety (`revokedNeverAsserted`, `incompleteBlocksAssertion`)
-- ============================================================================

inductive EpistemicStatus where
  | valid     (val : List UInt8) (turn : Nat)
  | revoked   (turn : Nat)
  | absent
  | modalOnly (rumor : List UInt8) (turn : Nat)
  deriving DecidableEq, Repr

inductive ControllerMode where
  | groundedCopyCite (val : List UInt8) (turn : Nat)
  | activeClarify
  | honestAbstain
  deriving DecidableEq, Repr

def isNonValid : EpistemicStatus → Bool
  | EpistemicStatus.valid _ _ => false
  | _                         => true

def controllerDecide (searchIncomplete : Bool) (live : List EpistemicStatus) : ControllerMode :=
  if searchIncomplete then
    ControllerMode.honestAbstain
  else
    match live with
    | [] => ControllerMode.honestAbstain
    | h :: tail =>
      if tail.all (fun s => s == h) then
        match h with
        | EpistemicStatus.valid v t => ControllerMode.groundedCopyCite v t
        | EpistemicStatus.revoked _ => ControllerMode.honestAbstain
        | EpistemicStatus.absent    => ControllerMode.honestAbstain
        | EpistemicStatus.modalOnly _ _ => ControllerMode.honestAbstain
      else
        ControllerMode.activeClarify

/-- Theorem 3a: Unanimous revoked / absent / modal-only status strictly forces `honestAbstain`. -/
theorem revokedNeverAsserted (searchIncomplete : Bool) (h : EpistemicStatus) (tail : List EpistemicStatus)
    (hNonVal : isNonValid h = true)
    (hUnan   : tail.all (fun s => s == h) = true) :
    controllerDecide searchIncomplete (h :: tail) = ControllerMode.honestAbstain ∧
    (∀ v t, controllerDecide searchIncomplete (h :: tail) ≠ ControllerMode.groundedCopyCite v t) := by
  have hAbst : controllerDecide searchIncomplete (h :: tail) = ControllerMode.honestAbstain := by
    unfold controllerDecide
    cases searchIncomplete with
    | true => rfl
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, hUnan]
      cases h with
      | valid _ _ => simp [isNonValid] at hNonVal
      | revoked _ => rfl
      | absent => rfl
      | modalOnly _ _ => rfl
  exact ⟨hAbst, fun v t hEq => by rw [hAbst] at hEq; cases hEq⟩

/-- Theorem 3b (stronger): Even without unanimity, if ANY live hypothesis is revoked/absent/modal-only,
    the controller NEVER emits `groundedCopyCite`. -/
theorem anyNonValidBlocksCopyCite (searchIncomplete : Bool) (live : List EpistemicStatus)
    (s : EpistemicStatus) (hMem : s ∈ live) (hNonVal : isNonValid s = true) :
    ∀ v t, controllerDecide searchIncomplete live ≠ ControllerMode.groundedCopyCite v t := by
  intro v t hEq
  unfold controllerDecide at hEq
  cases searchIncomplete with
  | true => simp at hEq
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte] at hEq
    cases hlive : live with
    | nil =>
      rw [hlive] at hMem
      cases hMem
    | cons head tail =>
      simp only [hlive] at hEq hMem
      cases hAll : tail.all (fun x => x == head) with
      | false =>
        simp [hAll] at hEq
      | true =>
        simp only [hAll, ↓reduceIte] at hEq
        have hEqHead : s = head := by
          rcases List.mem_cons.mp hMem with rfl | hInTail
          · rfl
          · exact eq_of_beq (List.all_eq_true.mp hAll s hInTail)
        rw [← hEqHead] at hEq
        cases s with
        | valid _ _ => simp [isNonValid] at hNonVal
        | revoked _ => cases hEq
        | absent => cases hEq
        | modalOnly _ _ => cases hEq

/-- Theorem 4: `searchIncomplete = true` strictly forces `honestAbstain` and blocks `groundedCopyCite`. -/
theorem incompleteBlocksAssertion (live : List EpistemicStatus) :
    controllerDecide true live = ControllerMode.honestAbstain ∧
    (∀ v t, controllerDecide true live ≠ ControllerMode.groundedCopyCite v t) := by
  constructor
  · simp [controllerDecide]
  · intro v t h
    simp [controllerDecide] at h

-- ============================================================================
-- 5. Strictly Causal Completed-Segment Non-Leakage (`segmentChannelCausalNonLeakage`)
-- ============================================================================

def segContextAt {S : Type} (step : S → UInt8 → S) (init : S) (xs : List UInt8) (t : Nat) : S :=
  (xs.take t).foldl step init

theorem listTakeEqOfPrefixEq {α : Type} :
    ∀ (t : Nat) (xs ys : List α), (∀ i, i < t → xs[i]? = ys[i]?) → xs.take t = ys.take t
  | 0, _, _, _ => by simp
  | t + 1, [], [], _ => by simp
  | t + 1, [], y :: ys, h => by
    have h0 := h 0 (Nat.zero_lt_succ t)
    simp at h0
  | t + 1, x :: xs, [], h => by
    have h0 := h 0 (Nat.zero_lt_succ t)
    simp at h0
  | t + 1, x :: xs, y :: ys, h => by
    have h0 := h 0 (Nat.zero_lt_succ t)
    simp at h0
    subst h0
    simp only [List.take_succ_cons]
    congr 1
    apply listTakeEqOfPrefixEq t xs ys
    intro i hi
    have hsucc := h (i + 1) (Nat.succ_lt_succ hi)
    simpa using hsucc

/-- Theorem 5: Completed-segment context at position `t` is strictly invariant to any modification
    of bytes at indices `>= t` (zero lookahead / zero future-byte leakage). -/
theorem segmentChannelCausalNonLeakage {S : Type} (step : S → UInt8 → S) (init : S)
    (xs ys : List UInt8) (t : Nat)
    (hPrefix : ∀ i, i < t → xs[i]? = ys[i]?) :
    segContextAt step init xs t = segContextAt step init ys t := by
  unfold segContextAt
  rw [listTakeEqOfPrefixEq t xs ys hPrefix]

-- ============================================================================
-- 6. Strictly O(L) Linear End-to-End Pipeline Work (`coupledPipelineLinearWork`)
-- ============================================================================

structure TurnWorkTrace where
  gateWork  : Nat
  followers : Nat
  hyps      : Nat
  copyLen   : Nat

def turnTotalWork (baseWork : Nat) (tr : TurnWorkTrace) : Nat :=
  tr.gateWork + tr.hyps * (baseWork + tr.followers) + tr.copyLen

/-- Theorem 6: Total end-to-end work over `L` turns with bounded gate checks, followers,
    hypotheses, and copy/citation emission length is `<= L * C` (strictly O(L), zero O(L^2)). -/
theorem coupledPipelineLinearWork
    (turns : List TurnWorkTrace)
    (baseWork G_CAP F_CAP H_CAP COPY_CAP : Nat)
    (hBound : ∀ tr ∈ turns,
      tr.gateWork ≤ G_CAP ∧ tr.followers ≤ F_CAP ∧ tr.hyps ≤ H_CAP ∧ tr.copyLen ≤ COPY_CAP) :
    (turns.map (turnTotalWork baseWork)).sum ≤
    turns.length * (G_CAP + H_CAP * (baseWork + F_CAP) + COPY_CAP) := by
  induction turns with
  | nil => simp
  | cons tr rest ih =>
    have htr := hBound tr (by simp)
    have hrest := ih (fun q hq => hBound q (List.mem_cons_of_mem tr hq))
    have hF : baseWork + tr.followers ≤ baseWork + F_CAP :=
      Nat.add_le_add_left htr.2.1 baseWork
    have hMul : tr.hyps * (baseWork + tr.followers) ≤ H_CAP * (baseWork + F_CAP) :=
      Nat.mul_le_mul htr.2.2.1 hF
    have hGateMul : tr.gateWork + tr.hyps * (baseWork + tr.followers) ≤ G_CAP + H_CAP * (baseWork + F_CAP) :=
      Nat.add_le_add htr.1 hMul
    have hTurn : turnTotalWork baseWork tr ≤ G_CAP + H_CAP * (baseWork + F_CAP) + COPY_CAP :=
      Nat.add_le_add hGateMul htr.2.2.2
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    rw [Nat.add_comm (rest.length * (G_CAP + H_CAP * (baseWork + F_CAP) + COPY_CAP))]
    exact Nat.add_le_add hTurn hrest

#print axioms entityGatePreservesTracked
#print axioms copyGateExactEmission
#print axioms revokedNeverAsserted
#print axioms anyNonValidBlocksCopyCite
#print axioms incompleteBlocksAssertion
#print axioms segmentChannelCausalNonLeakage
#print axioms coupledPipelineLinearWork

end Alana08
