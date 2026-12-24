/-!
  ALANA 0.10 — Standalone Formal Verification in Lean 4.36.0 (Zero Mathlib, 0 sorryAx).
  Certifies 7 concrete architectural theorems for the Composable 6-Micro-Op World Algebra,
  Bounded Non-Mutating Counterfactual Simulator, Contradiction Guard, and Program Committee:
  1. `purchaseConservesTotalMoney`: executing `comprar` conserves `money(buyer) + money(seller)` identically.
  2. `guardedPurchaseNonNegative`: when `Guard(money(buyer) >= price)` holds, post-purchase `money(buyer) >= 0`.
  3. `atomicSwapInvolution`: atomic `intercambiar` swaps owners of `itemA` & `itemB` without clobbering
     and is its own inverse (`swap (swap s) = s`).
  4. `simulatorNonMutating`: bounded counterfactual rollout (`depth <= 4`) returns a simulated outcome
     while leaving the real world state identically untouched.
  5. `contradictionGuardPreservesState`: a failed invariant guard returns `Contradiction` and preserves
     the prior consistent state unchanged.
  6. `programCommitteeSoundness`: unanimous agreement over a complete live program committee containing
     the true micro-program guarantees exact consequence (`0` errors).
  7. `microOpEngineLinearWork`: bounded program length (`<= 4`), bounded links (`<= 16`), bounded
     simulation depth (`<= 4`), and bounded hypotheses (`<= 8`) guarantee strictly O(1) work per turn
     (total work over `L` turns `<= L * C`).
-/

namespace Alana10

-- ============================================================================
-- Core Discrete World State Model (6-Micro-Op World Algebra)
-- ============================================================================

structure World where
  owner  : Nat → Option Nat
  holder : Nat → Option Nat
  money  : Nat → Int
  stock  : Nat → Int

inductive ContradictionKind where
  | insufficientFunds
  | ownershipMismatch
  | genericGuardFailure
  deriving DecidableEq, Repr

inductive StepOutcome where
  | committed     (world : World)
  | contradiction (kind : ContradictionKind) (world : World)

def StepOutcome.state : StepOutcome → World
  | StepOutcome.committed w       => w
  | StepOutcome.contradiction _ w => w

-- ============================================================================
-- 1 & 2. Purchase Conservation & Non-Negativity
--        (`purchaseConservesTotalMoney`, `guardedPurchaseNonNegative`)
-- ============================================================================

/-- Atomic 4-op `comprar`:
    1. Guard(money(buyer) >= price ∧ owner(item) == seller ∧ price >= 0)
    2. Bind(item, Owner, buyer)
    3. AddInt(buyer, Saldo, -price)
    4. AddInt(seller, Saldo, +price)
    Reads both balances from pre-step snapshot so even degenerate `buyer = seller` conserves total. -/
def execPurchaseRaw (w : World) (buyer seller item : Nat) (price : Int) : World :=
  { w with
    owner  := fun k => if k == item then some buyer else w.owner k
  , holder := fun k => if k == item then some buyer else w.holder k
  , money  := fun p =>
      if p == buyer && p == seller then w.money p
      else if p == buyer then w.money buyer - price
      else if p == seller then w.money seller + price
      else w.money p }

def execPurchaseGuarded (w : World) (buyer seller item : Nat) (price : Int) : StepOutcome :=
  if decide (w.money buyer ≥ price ∧ price ≥ 0) then
    if w.owner item == some seller then
      StepOutcome.committed (execPurchaseRaw w buyer seller item price)
    else
      StepOutcome.contradiction ContradictionKind.ownershipMismatch w
  else
    StepOutcome.contradiction ContradictionKind.insufficientFunds w

/-- Theorem 1: Executing `comprar` (for distinct buyer and seller, or even after guard)
    conserves `money(buyer) + money(seller)` identically. -/
theorem purchaseConservesTotalMoney (w : World) (buyer seller item : Nat) (price : Int) :
    let w' := execPurchaseRaw w buyer seller item price
    w'.money buyer + w'.money seller = w.money buyer + w.money seller := by
  by_cases hEq : buyer = seller
  · subst hEq
    simp [execPurchaseRaw]
  · have hbs : (buyer == seller) = false := beq_false_of_ne hEq
    have hsb : (seller == buyer) = false := beq_false_of_ne (Ne.symm hEq)
    simp only [execPurchaseRaw, beq_self_eq_true, hbs, hsb, Bool.true_and, Bool.false_and,
      Bool.false_eq_true, ↓reduceIte]
    omega

/-- Corollary 1b: Guarded `comprar` conserves `money(buyer) + money(seller)` in BOTH
    committed and rejected outcomes. -/
theorem guardedPurchaseConservesTotalMoney (w : World) (buyer seller item : Nat) (price : Int) :
    let w' := (execPurchaseGuarded w buyer seller item price).state
    w'.money buyer + w'.money seller = w.money buyer + w.money seller := by
  unfold execPurchaseGuarded
  split
  · split
    · exact purchaseConservesTotalMoney w buyer seller item price
    · rfl
  · rfl

/-- Theorem 2: When `Guard(money(buyer) >= price)` holds (and `price >= 0`),
    post-purchase `money(buyer) >= 0` (for both raw and guarded execution). -/
theorem guardedPurchaseNonNegative (w : World) (buyer seller item : Nat) (price : Int)
    (hFunds : w.money buyer ≥ price)
    (hPrice : price ≥ 0) :
    (execPurchaseRaw w buyer seller item price).money buyer ≥ 0 ∧
    (execPurchaseGuarded w buyer seller item price).state.money buyer ≥ 0 := by
  have hRaw : (execPurchaseRaw w buyer seller item price).money buyer ≥ 0 := by
    by_cases hEq : buyer = seller
    · subst hEq
      simp only [execPurchaseRaw, beq_self_eq_true, Bool.and_self, ↓reduceIte]
      omega
    · have hbs : (buyer == seller) = false := beq_false_of_ne hEq
      simp only [execPurchaseRaw, beq_self_eq_true, hbs, Bool.true_and, Bool.false_eq_true, ↓reduceIte]
      omega
  refine ⟨hRaw, ?_⟩
  unfold execPurchaseGuarded
  have hCond : decide (w.money buyer ≥ price ∧ price ≥ 0) = true := by
    simp [hFunds, hPrice]
  simp only [hCond, ↓reduceIte]
  split
  · exact hRaw
  · simp only [StepOutcome.state]
    omega

-- ============================================================================
-- 3. Atomic Simultaneous Swap Involution (`atomicSwapInvolution`)
-- ============================================================================

/-- Atomic simultaneous `intercambiar`: reads BOTH pre-step owners from `w` BEFORE writing,
    so `Bind(itemA, Owner, preOwner(itemB)); Bind(itemB, Owner, preOwner(itemA))` never clobbers! -/
def atomicSwap (w : World) (itemA itemB : Nat) : World :=
  let preA := w.owner itemA
  let preB := w.owner itemB
  { w with
    owner := fun k =>
      if k == itemA then preB
      else if k == itemB then preA
      else w.owner k }

/-- Theorem 3: Atomic `intercambiar` swaps owners of `itemA` and `itemB` without clobbering
    and is an exact involution: `atomicSwap (atomicSwap w itemA itemB) itemA itemB = w`. -/
theorem atomicSwapInvolution (w : World) (itemA itemB : Nat) :
    (atomicSwap w itemA itemB).owner itemA = w.owner itemB ∧
    (atomicSwap w itemA itemB).owner itemB = w.owner itemA ∧
    atomicSwap (atomicSwap w itemA itemB) itemA itemB = w := by
  have hA : (atomicSwap w itemA itemB).owner itemA = w.owner itemB := by
    simp [atomicSwap]
  have hB : (atomicSwap w itemA itemB).owner itemB = w.owner itemA := by
    by_cases hEq : itemB = itemA
    · subst hEq
      simp [atomicSwap]
    · simp only [atomicSwap]
      have hne : (itemB == itemA) = false := beq_false_of_ne hEq
      simp [hne]
  refine ⟨hA, hB, ?_⟩
  cases w with
  | mk ow ho mo st =>
    simp only [atomicSwap]
    congr 1
    funext k
    by_cases hkA : k = itemA
    · subst hkA
      by_cases hAB : k = itemB
      · subst hAB; simp
      · have hne : (itemB == k) = false := beq_false_of_ne (Ne.symm hAB)
        simp [hne]
    · have hneA : (k == itemA) = false := beq_false_of_ne hkA
      by_cases hkB : k = itemB
      · subst hkB
        simp [hneA]
      · have hneB : (k == itemB) = false := beq_false_of_ne hkB
        simp [hneA, hneB]

-- ============================================================================
-- 4. Bounded Non-Mutating Counterfactual Simulator (`simulatorNonMutating`)
-- ============================================================================

def MAX_SIM_DEPTH : Nat := 4

inductive SimAction where
  | purchase (buyer seller item : Nat) (price : Int)
  | transfer (fromP toP : Nat) (amount : Int)
  | swap     (itemA itemB : Nat)
  deriving DecidableEq, Repr

def execTransferGuarded (w : World) (fromP toP : Nat) (amount : Int) : StepOutcome :=
  if decide (w.money fromP ≥ amount ∧ amount ≥ 0) then
    StepOutcome.committed
      { w with
        money := fun p =>
          if p == fromP && p == toP then w.money p
          else if p == fromP then w.money fromP - amount
          else if p == toP then w.money toP + amount
          else w.money p }
  else
    StepOutcome.contradiction ContradictionKind.insufficientFunds w

def execSimAction (w : World) : SimAction → StepOutcome
  | SimAction.purchase b s i p => execPurchaseGuarded w b s i p
  | SimAction.transfer f t a   => execTransferGuarded w f t a
  | SimAction.swap a b         => StepOutcome.committed (atomicSwap w a b)

def rolloutBounded (simWorld : World) (plan : List SimAction) (fuel : Nat) : StepOutcome :=
  match fuel, plan with
  | 0, _         => StepOutcome.committed simWorld
  | _, []        => StepOutcome.committed simWorld
  | fuel' + 1, act :: rest =>
    match execSimAction simWorld act with
    | StepOutcome.committed w' => rolloutBounded w' rest fuel'
    | StepOutcome.contradiction k wFail => StepOutcome.contradiction k wFail

structure SimReport where
  realWorld : World
  outcome   : StepOutcome
  stepsCap  : Nat

/-- Pure non-mutating simulator: evaluates up to `MAX_SIM_DEPTH = 4` hypothetical actions on a
    separate rollout copy and returns both the original `realWorld` and the simulated `outcome`. -/
def simulatePlan (realWorld : World) (plan : List SimAction) : SimReport :=
  { realWorld := realWorld
  , outcome   := rolloutBounded realWorld (plan.take MAX_SIM_DEPTH) MAX_SIM_DEPTH
  , stepsCap  := Nat.min plan.length MAX_SIM_DEPTH }

/-- Theorem 4: Bounded counterfactual rollout (`depth <= 4`) never mutates the real world state
    and strictly respects `stepsCap <= MAX_SIM_DEPTH`. -/
theorem simulatorNonMutating (w : World) (plan : List SimAction) :
    (simulatePlan w plan).realWorld = w ∧
    (simulatePlan w plan).stepsCap ≤ MAX_SIM_DEPTH := by
  constructor
  · rfl
  · exact Nat.min_le_right plan.length MAX_SIM_DEPTH

-- ============================================================================
-- 5. Contradiction Guard Preserves State (`contradictionGuardPreservesState`)
-- ============================================================================

def applyGuarded (guardOk : World → Bool) (kind : ContradictionKind) (commit : World → World)
    (w : World) : StepOutcome :=
  if guardOk w then
    StepOutcome.committed (commit w)
  else
    StepOutcome.contradiction kind w

/-- Theorem 5: Whenever an invariant guard fails, `applyGuarded` returns `Contradiction`
    and preserves the prior consistent world state identically unchanged. -/
theorem contradictionGuardPreservesState
    (guardOk : World → Bool) (kind : ContradictionKind) (commit : World → World) (w : World)
    (hFail : guardOk w = false) :
    applyGuarded guardOk kind commit w = StepOutcome.contradiction kind w ∧
    (applyGuarded guardOk kind commit w).state = w := by
  simp [applyGuarded, hFail, StepOutcome.state]

-- ============================================================================
-- 6. Program Committee Soundness (`programCommitteeSoundness`)
-- ============================================================================

inductive ProgramDecision (α : Type) where
  | answer  (val : α)
  | clarify
  | abstainIncomplete
  deriving DecidableEq, Repr

def decideCommittee {α : Type} [BEq α] (searchIncomplete : Bool) (evals : List α) : ProgramDecision α :=
  if searchIncomplete then
    ProgramDecision.abstainIncomplete
  else
    match evals with
    | [] => ProgramDecision.abstainIncomplete
    | h :: tail =>
      if tail.all (fun x => x == h) then
        ProgramDecision.answer h
      else
        ProgramDecision.clarify

/-- Theorem 6: Under a complete (`searchIncomplete = false`) live program committee that contains
    the true micro-program `trueProg`, unanimous agreement guarantees the emitted answer equals
    the exact consequence `eval trueProg` (`0` errors). -/
theorem programCommitteeSoundness {P α : Type} [BEq α] [LawfulBEq α]
    (eval : P → α) (committee : List P) (trueProg : P) (ans : α)
    (hMem : trueProg ∈ committee)
    (hDec : decideCommittee false (committee.map eval) = ProgramDecision.answer ans) :
    ans = eval trueProg := by
  unfold decideCommittee at hDec
  simp only [Bool.false_eq_true, ↓reduceIte] at hDec
  cases hComm : committee with
  | nil =>
    rw [hComm] at hMem
    cases hMem
  | cons p0 rest =>
    simp only [hComm, List.map_cons] at hDec
    rw [hComm] at hMem
    cases hAll : (rest.map eval).all (fun x => x == eval p0) with
    | false =>
      simp [hAll] at hDec
    | true =>
      simp only [hAll, ↓reduceIte] at hDec
      cases hDec
      rcases List.mem_cons.mp hMem with rfl | hInRest
      · rfl
      · have hInMap : eval trueProg ∈ rest.map eval := List.mem_map.mpr ⟨trueProg, hInRest, rfl⟩
        have hBeq : (eval trueProg == eval p0) = true := List.all_eq_true.mp hAll (eval trueProg) hInMap
        exact (eq_of_beq hBeq).symm

-- ============================================================================
-- 7. Strictly O(1) Per-Turn & O(L) Total Work (`microOpEngineLinearWork`)
-- ============================================================================

structure TurnBudget10 where
  progLen  : Nat
  links    : Nat
  hyps     : Nat
  simDepth : Nat

def turnWork10 (tr : TurnBudget10) : Nat :=
  tr.hyps * (tr.progLen * (1 + tr.links)) + tr.simDepth * (4 * (1 + tr.links))

/-- Theorem 7: With bounded program length (`<= 4`), bounded links (`<= 16`), bounded hypotheses
    (`<= 8`), and bounded simulation depth (`<= 4`), every turn performs strictly O(1) work
    and total work across `L` turns is `<= L * C` (strictly O(L), zero quadratic blowup). -/
theorem microOpEngineLinearWork
    (turns : List TurnBudget10)
    (PROG_CAP LINK_CAP HYP_CAP SIM_CAP : Nat)
    (hBound : ∀ tr ∈ turns,
      tr.progLen ≤ PROG_CAP ∧ tr.links ≤ LINK_CAP ∧ tr.hyps ≤ HYP_CAP ∧ tr.simDepth ≤ SIM_CAP) :
    (turns.map turnWork10).sum ≤
    turns.length * (HYP_CAP * (PROG_CAP * (1 + LINK_CAP)) + SIM_CAP * (4 * (1 + LINK_CAP))) := by
  induction turns with
  | nil => simp
  | cons tr rest ih =>
    have htr := hBound tr (by simp)
    have hrest := ih (fun q hq => hBound q (List.mem_cons_of_mem tr hq))
    have hLinks : 1 + tr.links ≤ 1 + LINK_CAP := Nat.add_le_add_left htr.2.1 1
    have hProg : tr.progLen * (1 + tr.links) ≤ PROG_CAP * (1 + LINK_CAP) :=
      Nat.mul_le_mul htr.1 hLinks
    have hHyp : tr.hyps * (tr.progLen * (1 + tr.links)) ≤ HYP_CAP * (PROG_CAP * (1 + LINK_CAP)) :=
      Nat.mul_le_mul htr.2.2.1 hProg
    have hSim1 : 4 * (1 + tr.links) ≤ 4 * (1 + LINK_CAP) :=
      Nat.mul_le_mul_left 4 hLinks
    have hSim : tr.simDepth * (4 * (1 + tr.links)) ≤ SIM_CAP * (4 * (1 + LINK_CAP)) :=
      Nat.mul_le_mul htr.2.2.2 hSim1
    have hTurn : turnWork10 tr ≤
        HYP_CAP * (PROG_CAP * (1 + LINK_CAP)) + SIM_CAP * (4 * (1 + LINK_CAP)) :=
      Nat.add_le_add hHyp hSim
    let C := HYP_CAP * (PROG_CAP * (1 + LINK_CAP)) + SIM_CAP * (4 * (1 + LINK_CAP))
    change turnWork10 tr ≤ C at hTurn
    change (rest.map turnWork10).sum ≤ rest.length * C at hrest
    change ((tr :: rest).map turnWork10).sum ≤ (tr :: rest).length * C
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul, Nat.add_comm (rest.length * C) C]
    exact Nat.add_le_add hTurn hrest

#print axioms purchaseConservesTotalMoney
#print axioms guardedPurchaseConservesTotalMoney
#print axioms guardedPurchaseNonNegative
#print axioms atomicSwapInvolution
#print axioms simulatorNonMutating
#print axioms contradictionGuardPreservesState
#print axioms programCommitteeSoundness
#print axioms microOpEngineLinearWork

end Alana10
