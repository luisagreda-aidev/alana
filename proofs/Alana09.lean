/-!
  ALANA 0.9 — Standalone Formal Verification in Lean 4.36.0 (Zero Mathlib, 0 sorryAx).
  Certifies 6 concrete architectural invariants spanning Part A (OOV Epistemic Frame Gate)
  and Part B (Minimal Perfect Hashing + 4-Byte Packing + Stolcke Information-Gain Pruning):

  1. `epistemicFrameGateBlocksOov`: any OOV framing prefix over a tracked entity opens a 3-way
     epistemic committee (`Confirmed | ModalRumor | RetroCorrection`) and strictly blocks silent
     `Confirmed` assertion whenever hypotheses disagree.
  2. `epistemicFrame1TurnCollapse`: one distinguishing clarification answer uniquely collapses the
     3-way epistemic frame committee to the singleton true mode (and caches it deterministically).
  3. `mphBijectionFullOccupancy`: any injective hash of `N` distinct keys into `[0, N)` is
     surjective onto `[0, N)` — achieving 100% slot occupancy (zero empty slots).
  4. `pack4ByteExact`: 32-bit MPH slot `(tag16, c0_6, c1_6, b0_2, b1_2)` packs into `< 2^32`
     and unpacks losslessly for all valid bounds.
  5. `infoGainPruneBoundedShift`: Stolcke integer information-gain pruning within `δ` of parent
     logit provably bounds logit distortion by `δ` (and by `thresh / m` for count `tot ≥ m`).
  6. `frameGateBoundedO1Work`: OOV epistemic frame gating keeps per-turn work strictly O(1)
     and total work across `L` turns `≤ L * C` (zero quadratic blowup).
-/

namespace Alana09

-- ============================================================================
-- 1. OOV Epistemic Frame Gate (`epistemicFrameGateBlocksOov`)
-- ============================================================================

inductive EpistemicMode where
  | confirmed
  | modalRumor
  | retroCorrection
  deriving DecidableEq, Repr

inductive FrameGateStepResult where
  | ignoredDistractor
  | deterministicMode (m : EpistemicMode)
  | committee3 (hyps : List EpistemicMode)
  deriving DecidableEq, Repr

def threeWayCommittee : List EpistemicMode :=
  [EpistemicMode.confirmed, EpistemicMode.modalRumor, EpistemicMode.retroCorrection]

/-- General OOV Epistemic Frame Gate transition:
    - If irrelevant (touches no tracked entity & proposes no target relation) -> `ignoredDistractor`.
    - If known in train/cached lexicon (`some m`) -> `deterministicMode m` (O(1), 0 branching).
    - If OOV (`none`) AND relevant -> opens the 3-way committee `[confirmed, modalRumor, retroCorrection]`. -/
def frameGateStep (lexLookup : Option EpistemicMode) (relevant : Bool) : FrameGateStepResult :=
  if !relevant then
    FrameGateStepResult.ignoredDistractor
  else
    match lexLookup with
    | some m => FrameGateStepResult.deterministicMode m
    | none   => FrameGateStepResult.committee3 threeWayCommittee

inductive FrameQueryDecision where
  | assertValue (v : Nat)
  | abstainClarify
  deriving DecidableEq, Repr

def resolveCommittee (vals : List Nat) : FrameQueryDecision :=
  match vals with
  | [] => FrameQueryDecision.abstainClarify
  | v0 :: rest =>
    if rest.all (fun v => v == v0) then
      FrameQueryDecision.assertValue v0
    else
      FrameQueryDecision.abstainClarify

/-- Theorem 1: Any OOV framing prefix (`lexLookup = none`) over a tracked entity / target relation
    (`relevant = true`) opens the exact 3-way epistemic committee, strictly refuses silent `Confirmed`
    resolution, and whenever `modalRumor` (or `retroCorrection`) yields a distinct value from `confirmed`,
    the committee strictly emits `abstainClarify` rather than asserting the `confirmed` value. -/
theorem epistemicFrameGateBlocksOov (vConf vModal vRetro : Nat)
    (hDiff : vConf ≠ vModal ∨ vConf ≠ vRetro) :
    frameGateStep none true = FrameGateStepResult.committee3 threeWayCommittee ∧
    frameGateStep none true ≠ FrameGateStepResult.deterministicMode EpistemicMode.confirmed ∧
    resolveCommittee [vConf, vModal, vRetro] = FrameQueryDecision.abstainClarify := by
  refine ⟨rfl, ?_, ?_⟩
  · intro hEq
    cases hEq
  · unfold resolveCommittee
    cases hDiff with
    | inl hne =>
      have hbeq : (vModal == vConf) = false := beq_false_of_ne (Ne.symm hne)
      simp [hbeq]
    | inr hne =>
      have hbeq : (vRetro == vConf) = false := beq_false_of_ne (Ne.symm hne)
      simp [hbeq]

-- ============================================================================
-- 2. One-Turn Epistemic Frame Collapse & Permanent Caching (`epistemicFrame1TurnCollapse`)
-- ============================================================================

def reviseCommitteeByMode (trueMode : EpistemicMode) (hyps : List EpistemicMode) : List EpistemicMode :=
  hyps.filter (fun m => m == trueMode)

def learnFrameRule (lex : Nat → Option EpistemicMode) (frameId : Nat) (mode : EpistemicMode) :
    Nat → Option EpistemicMode :=
  fun k => if k == frameId then some mode else lex k

/-- Theorem 2: One distinguishing clarification answer `trueMode` uniquely collapses the 3-way
    epistemic frame committee to the singleton `[trueMode]`, AND caching `<frameId -> trueMode>`
    makes every subsequent encounter resolve deterministically in O(1) without branching. -/
theorem epistemicFrame1TurnCollapse (lex : Nat → Option EpistemicMode)
    (frameId : Nat) (trueMode : EpistemicMode) :
    reviseCommitteeByMode trueMode threeWayCommittee = [trueMode] ∧
    frameGateStep ((learnFrameRule lex frameId trueMode) frameId) true =
      FrameGateStepResult.deterministicMode trueMode := by
  constructor
  · cases trueMode <;> decide
  · simp [learnFrameRule, frameGateStep]

-- ============================================================================
-- 3. Minimal Perfect Hash 100% Slot Occupancy (`mphBijectionFullOccupancy`)
-- ============================================================================

private theorem mem_erase_of_ne {α : Type} [DecidableEq α] :
    ∀ {xs : List α} {a x : α}, x ∈ xs → x ≠ a → x ∈ xs.erase a
  | [], _, _, h, _ => by cases h
  | y :: ys, a, x, hmem, hne => by
    simp only [List.erase_cons]
    by_cases hya : y == a
    · have hy : y = a := eq_of_beq hya
      subst hy
      simp only [beq_self_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp hmem with rfl | htail
      · exact absurd rfl hne
      · exact htail
    · simp only [hya, Bool.false_eq_true, ↓reduceIte]
      rcases List.mem_cons.mp hmem with rfl | htail
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem y (mem_erase_of_ne htail hne)

private theorem mem_of_mem_erase {α : Type} [DecidableEq α] :
    ∀ {xs : List α} {a x : α}, x ∈ xs.erase a → x ∈ xs
  | [], _, _, h => by simp at h
  | y :: ys, a, x, h => by
    simp only [List.erase_cons] at h
    by_cases hya : y == a
    · simp only [hya, ↓reduceIte] at h
      exact List.mem_cons_of_mem y h
    · simp only [hya, Bool.false_eq_true, ↓reduceIte] at h
      rcases List.mem_cons.mp h with rfl | htail
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem y (mem_of_mem_erase htail)

private theorem nodup_erase {α : Type} [DecidableEq α] :
    ∀ {xs : List α} {a : α}, xs.Nodup → (xs.erase a).Nodup
  | [], _, h => by simp
  | y :: ys, a, h => by
    rw [List.nodup_cons] at h
    simp only [List.erase_cons]
    by_cases hya : y == a
    · simp only [hya, ↓reduceIte]
      exact h.2
    · simp only [hya, Bool.false_eq_true, ↓reduceIte]
      rw [List.nodup_cons]
      exact ⟨fun hm => h.1 (mem_of_mem_erase hm), nodup_erase h.2⟩

private theorem length_erase_of_mem {α : Type} [DecidableEq α] :
    ∀ {xs : List α} {a : α}, a ∈ xs → (xs.erase a).length + 1 = xs.length
  | [], _, h => by cases h
  | y :: ys, a, h => by
    simp only [List.erase_cons]
    by_cases hya : y == a
    · simp [hya]
    · simp only [hya, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      rcases List.mem_cons.mp h with rfl | htail
      · simp at hya
      · have ih := length_erase_of_mem htail
        omega

private theorem not_mem_erase_of_nodup {α : Type} [DecidableEq α] :
    ∀ {xs : List α} {a : α}, xs.Nodup → a ∉ xs.erase a
  | [], _, _ => by simp
  | y :: ys, a, h => by
    rw [List.nodup_cons] at h
    simp only [List.erase_cons]
    by_cases hya : y == a
    · have hy : y = a := eq_of_beq hya
      subst hy
      simp only [beq_self_eq_true, ↓reduceIte]
      exact h.1
    · simp only [hya, Bool.false_eq_true, ↓reduceIte]
      intro hm
      rcases List.mem_cons.mp hm with rfl | htail
      · simp at hya
      · exact not_mem_erase_of_nodup h.2 htail

/-- Theorem 3: A minimal perfect hash `h : α → Nat` mapping `N` distinct keys injectively into
    `[0, N)` is surjective onto `[0, N)` — every slot `s < N` is occupied by a unique key
    (`100%` slot occupancy, strictly zero empty slots!). -/
theorem mphBijectionFullOccupancy {α : Type} [DecidableEq α] :
    ∀ (N : Nat) (keys : List α) (h : α → Nat),
      keys.length = N →
      keys.Nodup →
      (∀ k ∈ keys, h k < N) →
      (∀ a ∈ keys, ∀ b ∈ keys, h a = h b → a = b) →
      ∀ s, s < N → ∃ k ∈ keys, h k = s
  | 0, _, _, _, _, _, _, s, hs => by omega
  | N + 1, keys, h, hLen, hNodup, hRange, hInj, s, hs => by
    by_cases hHitTop : ∃ k0 ∈ keys, h k0 = N
    · rcases hHitTop with ⟨k0, hk0Mem, hk0Eq⟩
      by_cases hsTop : s = N
      · exact ⟨k0, hk0Mem, hsTop ▸ hk0Eq⟩
      · have hsLt : s < N := by omega
        let keys' := keys.erase k0
        have hLen' : keys'.length = N := by
          have hl := length_erase_of_mem hk0Mem
          dsimp [keys']
          omega
        have hNodup' : keys'.Nodup := nodup_erase hNodup
        have hRange' : ∀ k ∈ keys', h k < N := by
          intro k hk
          have hkOrig : k ∈ keys := mem_of_mem_erase hk
          have hkLt : h k < N + 1 := hRange k hkOrig
          have hkNe : h k ≠ N := by
            intro heq
            have hEqK : k = k0 := hInj k hkOrig k0 hk0Mem (heq.trans hk0Eq.symm)
            subst hEqK
            exact not_mem_erase_of_nodup hNodup hk
          omega
        have hInj' : ∀ a ∈ keys', ∀ b ∈ keys', h a = h b → a = b := by
          intro a ha b hb heq
          exact hInj a (mem_of_mem_erase ha) b (mem_of_mem_erase hb) heq
        rcases mphBijectionFullOccupancy N keys' h hLen' hNodup' hRange' hInj' s hsLt with ⟨k, hkMem', hkEq⟩
        exact ⟨k, mem_of_mem_erase hkMem', hkEq⟩
    · -- No key hits slot `N`, so all `N + 1` distinct keys map injectively into `[0, N)`: impossible!
      cases hKeys : keys with
      | nil =>
        rw [hKeys] at hLen
        simp at hLen
      | cons kHead tail =>
        rw [hKeys] at hLen hNodup hRange hInj hHitTop
        rw [List.nodup_cons] at hNodup
        have hTailLen : tail.length = N := by simp at hLen; omega
        have hAllLtN : ∀ k ∈ kHead :: tail, h k < N := by
          intro k hk
          have hlt := hRange k hk
          have hne : h k ≠ N := fun heq => hHitTop ⟨k, hk, heq⟩
          omega
        have hTailRange : ∀ k ∈ tail, h k < N :=
          fun k hk => hAllLtN k (List.mem_cons_of_mem kHead hk)
        have hTailInj : ∀ a ∈ tail, ∀ b ∈ tail, h a = h b → a = b :=
          fun a ha b hb => hInj a (List.mem_cons_of_mem kHead ha) b (List.mem_cons_of_mem kHead hb)
        have hHeadLt : h kHead < N := hAllLtN kHead List.mem_cons_self
        rcases mphBijectionFullOccupancy N tail h hTailLen hNodup.2 hTailRange hTailInj (h kHead) hHeadLt with
          ⟨kDup, hkDupMem, hkDupEq⟩
        have hEqHead : kDup = kHead :=
          hInj kDup (List.mem_cons_of_mem kHead hkDupMem) kHead List.mem_cons_self hkDupEq
        subst hEqHead
        exact absurd hkDupMem hNodup.1

-- ============================================================================
-- 4. 4-Byte MPH Slot Bit-Exact Lossless Packing (`pack4ByteExact`)
--    Bit layout (32 bits): c0_6 (0..5) | c1_6 (6..11) | b0_2 (12..13) | b1_2 (14..15) | tag16 (16..31)
-- ============================================================================

def pack4Byte (tag16 c0 c1 b0 b1 : Nat) : Nat :=
  c0 + c1 * 64 + b0 * 4096 + b1 * 16384 + tag16 * 65536

def unpack4Byte (v : Nat) : Nat × Nat × Nat × Nat × Nat :=
  (v / 65536, v % 64, (v / 64) % 64, (v / 4096) % 4, (v / 16384) % 4)

/-- Theorem 4: For all valid bounds (`tag16 < 2^16, c0 < 64, c1 < 64, b0 < 4, b1 < 4`),
    packing into a 32-bit MPH slot stays strictly `< 2^32` and unpacks losslessly! -/
theorem pack4ByteExact (tag16 c0 c1 b0 b1 : Nat)
    (hTag : tag16 < 65536) (hC0 : c0 < 64) (hC1 : c1 < 64) (hB0 : b0 < 4) (hB1 : b1 < 4) :
    pack4Byte tag16 c0 c1 b0 b1 < 4294967296 ∧
    unpack4Byte (pack4Byte tag16 c0 c1 b0 b1) = (tag16, c0, c1, b0, b1) := by
  unfold pack4Byte unpack4Byte
  refine ⟨by omega, ?_⟩
  simp only [Prod.mk.injEq]
  refine ⟨by omega, by omega, by omega, by omega, by omega⟩

-- ============================================================================
-- 5. Stolcke Information-Gain Pruning Bounded Distortion (`infoGainPruneBoundedShift`)
-- ============================================================================

def absDiff (a b : Nat) : Nat :=
  if a ≥ b then a - b else b - a

/-- Pure-integer Stolcke information-gain pruning operator:
    replaces `childLogit` with `parentLogit` iff `tot * |childLogit - parentLogit| < thresh`
    and `|childLogit - parentLogit| ≤ δ`. -/
def igPrunedLogit (childLogit parentLogit tot thresh delta : Nat) : Nat :=
  if tot * absDiff childLogit parentLogit < thresh ∧ absDiff childLogit parentLogit ≤ delta then
    parentLogit
  else
    childLogit

/-- Theorem 5: Pruning a high-order child within `δ` of its surviving backoff parent
    provably bounds logit distortion by `δ`, AND whenever count `tot ≥ m > 0` with
    `tot * |child - parent| ≤ m * δ`, the pure product threshold alone guarantees `|child - parent| ≤ δ`. -/
theorem infoGainPruneBoundedShift (childLogit parentLogit tot thresh delta : Nat) :
    absDiff (igPrunedLogit childLogit parentLogit tot thresh delta) childLogit ≤ delta := by
  unfold igPrunedLogit
  split
  · rename_i hCond
    have hD := hCond.2
    unfold absDiff at hD ⊢
    by_cases h1 : childLogit ≥ parentLogit <;> by_cases h2 : parentLogit ≥ childLogit <;> simp [h1, h2] at hD ⊢ <;> omega
  · unfold absDiff
    simp

theorem infoGainThresholdImpliesDelta (childLogit parentLogit tot m delta : Nat)
    (hm : m > 0) (hTot : tot ≥ m)
    (hProd : tot * absDiff childLogit parentLogit ≤ m * delta) :
    absDiff childLogit parentLogit ≤ delta := by
  have h1 : m * absDiff childLogit parentLogit ≤ tot * absDiff childLogit parentLogit :=
    Nat.mul_le_mul_right (absDiff childLogit parentLogit) hTot
  have h2 : m * absDiff childLogit parentLogit ≤ m * delta := Nat.le_trans h1 hProd
  exact Nat.le_of_mul_le_mul_left h2 hm

-- ============================================================================
-- 6. Strictly O(1) Per-Turn / O(L) Total Work under OOV Frame Gating (`frameGateBoundedO1Work`)
-- ============================================================================

structure FrameTurnWork where
  prefixScan : Nat
  lexLookup  : Nat
  gateCheck  : Nat
  activeHyps : Nat
  followers  : Nat

def frameTurnCost (baseWork : Nat) (tr : FrameTurnWork) : Nat :=
  tr.prefixScan + tr.lexLookup + tr.gateCheck + tr.activeHyps * (baseWork + tr.followers)

/-- Theorem 6: Under compile-time bounds on framing-prefix scan (`≤ P_CAP`), lexicon lookup
    (`≤ LEX_CAP`), entity-relevance gate (`≤ G_CAP`), active hypotheses (`≤ H_CAP = 8`), and
    followers (`≤ F_CAP = 16`), total work across `L` turns is `≤ L * C` (strictly O(1)/turn). -/
theorem frameGateBoundedO1Work
    (turns : List FrameTurnWork)
    (baseWork P_CAP LEX_CAP G_CAP H_CAP F_CAP : Nat)
    (hBound : ∀ tr ∈ turns,
      tr.prefixScan ≤ P_CAP ∧
      tr.lexLookup ≤ LEX_CAP ∧
      tr.gateCheck ≤ G_CAP ∧
      tr.activeHyps ≤ H_CAP ∧
      tr.followers ≤ F_CAP) :
    (turns.map (frameTurnCost baseWork)).sum ≤
    turns.length * (P_CAP + LEX_CAP + G_CAP + H_CAP * (baseWork + F_CAP)) := by
  induction turns with
  | nil => simp
  | cons tr rest ih =>
    have htr := hBound tr (by simp)
    have hrest := ih (fun q hq => hBound q (List.mem_cons_of_mem tr hq))
    have hF : baseWork + tr.followers ≤ baseWork + F_CAP :=
      Nat.add_le_add_left htr.2.2.2.2 baseWork
    have hMul : tr.activeHyps * (baseWork + tr.followers) ≤ H_CAP * (baseWork + F_CAP) :=
      Nat.mul_le_mul htr.2.2.2.1 hF
    have hPre : tr.prefixScan + tr.lexLookup + tr.gateCheck ≤ P_CAP + LEX_CAP + G_CAP := by
      omega
    have hTurn : frameTurnCost baseWork tr ≤ P_CAP + LEX_CAP + G_CAP + H_CAP * (baseWork + F_CAP) :=
      Nat.add_le_add hPre hMul
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]
    rw [Nat.add_comm (rest.length * (P_CAP + LEX_CAP + G_CAP + H_CAP * (baseWork + F_CAP)))]
    exact Nat.add_le_add hTurn hrest

#print axioms epistemicFrameGateBlocksOov
#print axioms epistemicFrame1TurnCollapse
#print axioms mphBijectionFullOccupancy
#print axioms pack4ByteExact
#print axioms infoGainPruneBoundedShift
#print axioms infoGainThresholdImpliesDelta
#print axioms frameGateBoundedO1Work

end Alana09
