/-!
  ALANA 0.7 — Formal Verification in Standalone Lean 4.36.0 (Zero Mathlib, 0 sorryAx).
  Certifies:
  1. `stateDistinguishesOrderSwapNow`: swapped distinct updates yield distinct current states.
  2. `stateDistinguishesOrderSwapFirst`: swapped distinct updates yield distinct first-record states.
  3. `strictO1TurnWork`: bounded followers (<= CAP) and bounded hypotheses (<= H_CAP) imply O(L) total work.
  4. `carryFollowPropagates`: moving a holder moves every carried follower to the new location.
  5. `dropFreezeDetaches`: dropping an object preserves its drop location and detaches it from future holder moves.
  6. `negationPreservesHistory`: revoking/negating current state strictly preserves first-record history.
  7. `committeeConditionalSoundness`: complete unanimous committee containing truth implies zero errors.
  8. `incompleteSearchGuard`: truncated hypothesis search strictly abstains (`none`).
-/

namespace Alana07

structure World where
  pos       : Nat → Option Nat
  owner     : Nat → Option Nat
  histFirst : Nat → Option Nat
  histNow   : Nat → Option Nat
  revoked   : Nat → Bool

def emptyWorld : World :=
  { pos       := fun _ => none
  , owner     := fun _ => none
  , histFirst := fun _ => none
  , histNow   := fun _ => none
  , revoked   := fun _ => false }

def setFact (w : World) (k v : Nat) : World :=
  { w with
    histNow   := fun k' => if k' == k then some v else w.histNow k'
  , histFirst := fun k' =>
      if k' == k then
        match w.histFirst k with
        | some f => some f
        | none   => some v
      else w.histFirst k'
  , revoked   := fun k' => if k' == k then false else w.revoked k' }

def negateRevoke (w : World) (k : Nat) : World :=
  { w with
    histNow := fun k' => if k' == k then none else w.histNow k'
  , revoked := fun k' => if k' == k then true else w.revoked k' }

def pickUp (w : World) (holder obj : Nat) : World :=
  { w with
    owner := fun o => if o == obj then some holder else w.owner o
  , pos   := fun e => if e == obj then w.pos holder else w.pos e }

def moveFollow (w : World) (holder loc : Nat) : World :=
  { w with
    pos := fun e =>
      if (e == holder) || (w.owner e == some holder) then some loc else w.pos e }

def dropFreeze (w : World) (holder obj : Nat) : World :=
  { w with
    owner := fun o =>
      if (o == obj) && (w.owner o == some holder) then none else w.owner o }

-- Theorem 1: Order-swap updates produce strictly distinct current states.
theorem stateDistinguishesOrderSwapNow (k x y : Nat) (hne : x ≠ y) :
    (setFact (setFact emptyWorld k x) k y).histNow k ≠
    (setFact (setFact emptyWorld k y) k x).histNow k := by
  simp only [setFact, emptyWorld, beq_self_eq_true, ↓reduceIte]
  intro h
  exact hne (Option.some.inj h).symm

-- Theorem 2: Order-swap updates produce strictly distinct first-record historical states.
theorem stateDistinguishesOrderSwapFirst (k x y : Nat) (hne : x ≠ y) :
    (setFact (setFact emptyWorld k x) k y).histFirst k ≠
    (setFact (setFact emptyWorld k y) k x).histFirst k := by
  simp only [setFact, emptyWorld, beq_self_eq_true, ↓reduceIte]
  intro h
  exact hne (Option.some.inj h)

-- Helper: bounded single-turn cost under follower cap and hypothesis cap.
def turnWork (baseWork followers hyps : Nat) : Nat :=
  hyps * (baseWork + followers)

-- Theorem 3: Strictly O(1) work per turn => provably O(L) total work across L turns (zero O(L^2)).
theorem strictO1TurnWork (turns : List (Nat × Nat)) (baseWork CAP H_CAP : Nat)
    (hBound : ∀ p ∈ turns, p.1 ≤ CAP ∧ p.2 ≤ H_CAP) :
    (turns.map (fun p => turnWork baseWork p.1 p.2)).sum ≤
    turns.length * (H_CAP * (baseWork + CAP)) := by
  induction turns with
  | nil => simp
  | cons p rest ih =>
    have hp := hBound p (by simp)
    have hrest := ih (fun q hq => hBound q (List.mem_cons_of_mem p hq))
    have h1 : baseWork + p.1 ≤ baseWork + CAP := Nat.add_le_add_left hp.1 baseWork
    have hturn : turnWork baseWork p.1 p.2 ≤ H_CAP * (baseWork + CAP) :=
      Nat.mul_le_mul hp.2 h1
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    rw [Nat.add_comm (rest.length * (H_CAP * (baseWork + CAP)))]
    exact Nat.add_le_add hturn hrest

-- Theorem 4: Moving holder `p` to `loc` propagates to every carried follower `o`.
theorem carryFollowPropagates (w : World) (p o loc : Nat) (hown : w.owner o = some p) :
    (moveFollow w p loc).pos o = some loc := by
  simp [moveFollow, hown]

-- Theorem 5: Dropping `o` preserves `o`'s location and prevents future movement of `p` from altering `o`.
theorem dropFreezeDetaches (w : World) (p o loc1 loc2 : Nat)
    (hne : o ≠ p) (hown : w.owner o = some p) (hpos : w.pos o = some loc1) :
    (dropFreeze w p o).pos o = some loc1 ∧
    (moveFollow (dropFreeze w p o) p loc2).pos o = some loc1 := by
  constructor
  · exact hpos
  · simp [moveFollow, dropFreeze, hown, hpos, hne]

-- Theorem 6: Negating/revoking current state leaves historical first-record strictly intact.
theorem negationPreservesHistory (w : World) (k : Nat) :
    (negateRevoke w k).histFirst k = w.histFirst k ∧
    (negateRevoke w k).histNow k = none ∧
    (negateRevoke w k).revoked k = true := by
  simp [negateRevoke]

-- Bounded Hypothesis Committee with Incomplete-Search Guard
structure Committee (H : Type) where
  live             : List H
  searchIncomplete : Bool

def safeDecide {H Y : Type} [DecidableEq Y]
    (c : Committee H) (predict : H → Option Y) : Option Y :=
  if c.searchIncomplete then
    none
  else
    match c.live with
    | [] => none
    | h :: tail =>
      if tail.all (fun k => predict k == predict h) then predict h else none

def reviseCommittee {H Y : Type} [DecidableEq Y]
    (c : Committee H) (probe : H → Option Y) (obs : Y) : Committee H :=
  { c with live := c.live.filter (fun h => probe h == some obs) }

-- Theorem 7: Conditional soundness of complete unanimous committee (zero errors when truth in live).
theorem committeeConditionalSoundness {H Y : Type} [DecidableEq Y]
    (c : Committee H) (predict : H → Option Y) (h : H) (truth ans : Y)
    (hComp : c.searchIncomplete = false)
    (hMem : h ∈ c.live)
    (hTrue : predict h = some truth)
    (hDec : safeDecide c predict = some ans) :
    ans = truth := by
  unfold safeDecide at hDec
  rw [hComp] at hDec
  simp only [Bool.false_eq_true, ↓reduceIte] at hDec
  cases hlive : c.live with
  | nil =>
    rw [hlive] at hMem
    cases hMem
  | cons head tail =>
    simp only [hlive] at hDec hMem
    split at hDec
    · next hAll =>
      have hPred : predict h = some ans := by
        rcases List.mem_cons.mp hMem with rfl | hInTail
        · exact hDec
        · have hEq := List.all_eq_true.mp hAll h hInTail
          exact (eq_of_beq hEq).trans hDec
      exact Option.some.inj (hPred.symm.trans hTrue)
    · contradiction

-- Corollary: Active revision preserves soundness when ground truth agrees with clarifying answer.
theorem committeeReviseSoundness {H Y : Type} [DecidableEq Y]
    (c : Committee H) (probe future : H → Option Y) (h : H) (obs truth ans : Y)
    (hComp : c.searchIncomplete = false)
    (hMem : h ∈ c.live)
    (hObs : probe h = some obs)
    (hTrue : future h = some truth)
    (hDec : safeDecide (reviseCommittee c probe obs) future = some ans) :
    ans = truth := by
  apply committeeConditionalSoundness (reviseCommittee c probe obs) future h truth ans hComp
  · simp [reviseCommittee, hMem, hObs]
  · exact hTrue
  · exact hDec

-- Theorem 8: Truncated hypothesis search strictly abstains (never certifies incomplete consensus).
theorem incompleteSearchGuard {H Y : Type} [DecidableEq Y]
    (c : Committee H) (predict : H → Option Y)
    (hInc : c.searchIncomplete = true) :
    safeDecide c predict = none := by
  simp [safeDecide, hInc]

-- Explicit counterexample: if truth is NOT in live, consensus can still be wrong (honest boundary).
example :
    safeDecide ({ live := [1, 2], searchIncomplete := false } : Committee Nat)
               (fun _ => some false) = some false := by decide

#print axioms stateDistinguishesOrderSwapNow
#print axioms stateDistinguishesOrderSwapFirst
#print axioms strictO1TurnWork
#print axioms carryFollowPropagates
#print axioms dropFreezeDetaches
#print axioms negationPreservesHistory
#print axioms committeeConditionalSoundness
#print axioms committeeReviseSoundness
#print axioms incompleteSearchGuard

end Alana07
