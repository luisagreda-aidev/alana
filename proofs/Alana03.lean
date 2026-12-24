/- ALANA 0.3. Formal verification of autonomous neurogenesis, synaptic pruning,
   dynamic-topology exact LOBO memory, O(1) bounded local work, and schema locality.
   Zero Mathlib dependencies; standalone Lean 4 core (`lean Alana03.lean`). -/
namespace Alana03

/-! ## 1. Exact LOBO count & distinct-block cell (dynamic key channel) -/

structure Cell where
  total : Nat
  blocks : Nat
  byBlock : Nat → Nat

def emptyCell : Cell := ⟨0, 0, fun _ => 0⟩

def learnOne (c : Cell) (g : Nat) : Cell :=
  { total := c.total + 1
    blocks := c.blocks + if c.byBlock g = 0 then 1 else 0
    byBlock := fun s => if s = g then c.byBlock s + 1 else c.byBlock s }

def learnAll (xs : List Nat) : Cell :=
  xs.foldl learnOne emptyCell

def readOmit (c : Cell) (drop : Option Nat) : Nat × Nat :=
  match drop with
  | none => (c.total, c.blocks)
  | some g => (c.total - c.byBlock g, c.blocks - if c.byBlock g > 0 then 1 else 0)

def countId (xs : List Nat) (g : Nat) : Nat :=
  (xs.filter (fun s => decide (s = g))).length

def refTotal (xs : List Nat) (drop : Option Nat) : Nat :=
  match drop with
  | none => xs.length
  | some g => (xs.filter (fun s => decide (s ≠ g))).length

def distinctIds : List Nat → List Nat
  | [] => []
  | x :: xs =>
    let rest := distinctIds xs
    if x ∈ rest then rest else x :: rest

def refBlocks (xs : List Nat) (drop : Option Nat) : Nat :=
  match drop with
  | none => (distinctIds xs).length
  | some g => (distinctIds (xs.filter (fun s => decide (s ≠ g)))).length

private theorem mem_distinctIds {xs : List Nat} {x : Nat} :
    x ∈ distinctIds xs ↔ x ∈ xs := by
  induction xs with
  | nil => simp [distinctIds]
  | cons a xs ih =>
    simp only [distinctIds]
    by_cases h : a ∈ distinctIds xs
    · simp only [h, ↓reduceIte, ih, List.mem_cons]
      constructor
      · intro hx; exact Or.inr hx
      · intro hx
        cases hx with
        | inl heq => subst heq; exact ih.mp h
        | inr hmem => exact hmem
    · simp only [h, ↓reduceIte, List.mem_cons, ih]

private theorem countId_eq_zero_iff {xs : List Nat} {g : Nat} :
    countId xs g = 0 ↔ g ∉ xs := by
  induction xs with
  | nil => simp [countId]
  | cons a xs ih =>
    simp only [countId, List.filter_cons, List.mem_cons]
    by_cases h : a = g
    · subst h; simp
    · have hga : g ≠ a := fun e => h e.symm
      simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte, hga, false_or]
      simpa [countId] using ih

private theorem countId_pos_iff {xs : List Nat} {g : Nat} :
    countId xs g > 0 ↔ g ∈ xs := by
  constructor
  · intro hpos
    by_cases hmem : g ∈ xs
    · exact hmem
    · have h0 := countId_eq_zero_iff.mpr hmem; omega
  · intro hmem
    by_cases h0 : countId xs g = 0
    · exact False.elim (countId_eq_zero_iff.mp h0 hmem)
    · omega

private theorem filter_split_length (xs : List Nat) (g : Nat) :
    (xs.filter (fun s => decide (s ≠ g))).length + countId xs g = xs.length := by
  induction xs with
  | nil => simp [countId]
  | cons a xs ih =>
    simp only [countId, ne_eq] at ih
    simp only [countId, List.filter_cons, List.length_cons, ne_eq]
    by_cases h : a = g
    · subst h
      simp only [not_true_eq_false, decide_false, Bool.false_eq_true, ↓reduceIte,
        decide_true, List.length_cons]
      omega
    · simp only [h, not_false_eq_true, decide_true, ↓reduceIte,
        decide_false, Bool.false_eq_true, List.length_cons]
      omega

private theorem distinctIds_snoc (xs : List Nat) (g : Nat) :
    (distinctIds (xs ++ [g])).length =
      (distinctIds xs).length + if g ∈ xs then 0 else 1 := by
  induction xs with
  | nil => simp [distinctIds]
  | cons a xs ih =>
    simp only [List.cons_append, distinctIds]
    by_cases h1 : a ∈ distinctIds (xs ++ [g])
    · have ha_mem : a ∈ xs ∨ a = g := by
        have := mem_distinctIds.mp h1; simpa using this
      by_cases h2 : a ∈ distinctIds xs
      · simp only [h1, h2, ↓reduceIte, List.mem_cons]
        have hga : g = a → g ∈ xs := by
          intro heq; subst heq; exact mem_distinctIds.mp h2
        rw [ih]
        by_cases hgx : g ∈ xs
        · simp [hgx]
        · have hne : g ≠ a := fun heq => hgx (hga heq)
          simp [hgx, hne]
      · have hag : a = g := by
          cases ha_mem with
          | inl hm => exact False.elim (h2 (mem_distinctIds.mpr hm))
          | inr heq => exact heq
        subst hag
        have ha_not : a ∉ xs := fun hm => h2 (mem_distinctIds.mpr hm)
        simp only [h1, h2, ↓reduceIte, List.length_cons, List.mem_cons, true_or]
        rw [ih]
        simp [ha_not]
    · have h2 : a ∉ distinctIds xs := by
        intro hm
        exact h1 (mem_distinctIds.mpr (List.mem_append_left _ (mem_distinctIds.mp hm)))
      have hne : g ≠ a := by
        intro heq; subst heq
        exact h1 (mem_distinctIds.mpr (List.mem_append_right _ (by simp)))
      simp only [h1, h2, ↓reduceIte, List.length_cons, List.mem_cons, hne, false_or]
      rw [ih]
      omega

private theorem distinctIds_filter_ne_length (xs : List Nat) (g : Nat) :
    (distinctIds (xs.filter (fun s => decide (s ≠ g)))).length +
      (if g ∈ xs then 1 else 0) = (distinctIds xs).length := by
  induction xs with
  | nil => simp [distinctIds]
  | cons a xs ih =>
    simp only [List.filter_cons]
    by_cases hag : a = g
    · subst hag
      simp only [ne_eq, not_true_eq_false, decide_false, Bool.false_eq_true, ↓reduceIte,
        distinctIds, List.mem_cons, true_or]
      by_cases hmem : a ∈ distinctIds xs
      · have hax : a ∈ xs := mem_distinctIds.mp hmem
        simp only [hmem, ↓reduceIte]
        simpa [hax] using ih
      · have hax : a ∉ xs := fun hm => hmem (mem_distinctIds.mpr hm)
        simp only [hmem, ↓reduceIte, List.length_cons]
        simp only [hax, ↓reduceIte, Nat.add_zero] at ih
        rw [ih]
    · simp only [ne_eq, hag, not_false_eq_true, decide_true, ↓reduceIte, distinctIds]
      have hga : g ≠ a := fun h => hag h.symm
      by_cases h1 : a ∈ distinctIds (xs.filter (fun s => decide (s ≠ g)))
      · have hax : a ∈ xs := (List.mem_filter.mp (mem_distinctIds.mp h1)).1
        have h2 : a ∈ distinctIds xs := mem_distinctIds.mpr hax
        simp only [h1, h2, ↓reduceIte, List.mem_cons, hga, false_or]
        exact ih
      · have h2 : a ∉ distinctIds xs := by
          intro hm
          have hax : a ∈ xs := mem_distinctIds.mp hm
          have hf : a ∈ xs.filter (fun s => decide (s ≠ g)) :=
            List.mem_filter.mpr ⟨hax, by simp [hag]⟩
          exact h1 (mem_distinctIds.mpr hf)
        simp only [h1, h2, ↓reduceIte, List.length_cons, List.mem_cons, hga, false_or]
        simp only [ne_eq] at ih
        omega

private structure CellInv (c : Cell) (xs : List Nat) : Prop where
  htot : c.total = xs.length
  hblk : c.blocks = (distinctIds xs).length
  hby : ∀ s, c.byBlock s = countId xs s

private theorem learnAll_inv (xs : List Nat) : CellInv (learnAll xs) xs := by
  suffices h : ∀ (ys : List Nat) (c : Cell), CellInv c ys →
      ∀ (zs : List Nat), CellInv (zs.foldl learnOne c) (ys ++ zs) by
    simpa [learnAll] using h [] emptyCell ⟨rfl, rfl, fun _ => rfl⟩ xs
  intro ys c hc zs
  induction zs generalizing ys c with
  | nil => simpa using hc
  | cons g zs ih =>
    have hstep : CellInv (learnOne c g) (ys ++ [g]) := by
      refine ⟨?_, ?_, ?_⟩
      · simp [learnOne, hc.htot]
      · simp only [learnOne, hc.hblk, hc.hby, distinctIds_snoc]
        by_cases hmem : g ∈ ys
        · have hne : countId ys g ≠ 0 := by
            have := countId_pos_iff.mpr hmem; omega
          simp [hmem, hne]
        · have h0 : countId ys g = 0 := countId_eq_zero_iff.mpr hmem
          simp [hmem, h0]
      · intro s
        simp only [learnOne, hc.hby, countId, List.filter_append, List.length_append,
          List.filter_cons, List.filter_nil]
        by_cases hsg : s = g
        · subst hsg; simp
        · have hgs : g ≠ s := fun h => hsg h.symm
          simp [hsg, hgs]
    have := ih (ys ++ [g]) (learnOne c g) hstep
    simpa [List.append_assoc] using this

theorem exactCellLobo (xs : List Nat) (drop : Option Nat) :
    readOmit (learnAll xs) drop = (refTotal xs drop, refBlocks xs drop) := by
  have inv := learnAll_inv xs
  cases drop with
  | none =>
    simp [readOmit, refTotal, refBlocks, inv.htot, inv.hblk]
  | some g =>
    simp only [readOmit, refTotal, refBlocks, inv.htot, inv.hblk, inv.hby, Prod.mk.injEq]
    constructor
    · have hsplit := filter_split_length xs g; omega
    · have hlen := distinctIds_filter_ne_length xs g
      by_cases hmem : g ∈ xs
      · have hpos : countId xs g > 0 := countId_pos_iff.mpr hmem
        simp only [hpos, ↓reduceIte]
        simp only [hmem, ↓reduceIte] at hlen
        omega
      · have h0 : countId xs g = 0 := countId_eq_zero_iff.mpr hmem
        have hnotpos : ¬ (countId xs g > 0) := by omega
        simp only [hnotpos, ↓reduceIte, Nat.sub_zero]
        simp only [hmem, ↓reduceIte, Nat.add_zero] at hlen
        exact hlen.symm

/-! ## 2. Dynamic-topology LOBO memory and schema locality -/

/-- A training event records a window ID and its training block source ID. -/
abbrev Event := Nat × Nat

/-- Extract the source-ID history matching schema `s` and query window `q`
    under schema evaluator `eval : SchemaId → WindowId → Option KeyId`. -/
def matchingSources (eval : Nat → Nat → Option Nat) (s : Nat) (H : List Event) (q : Nat) : List Nat :=
  match eval s q with
  | none => []
  | some k => (H.filter (fun ev => decide (eval s ev.1 = some k))).map Prod.snd

def readSlot (eval : Nat → Nat → Option Nat) (s : Nat) (H : List Event) (q : Nat) (drop : Option Nat) : Nat × Nat :=
  readOmit (learnAll (matchingSources eval s H q)) drop

def refSlot (eval : Nat → Nat → Option Nat) (s : Nat) (H : List Event) (q : Nat) (drop : Option Nat) : Nat × Nat :=
  let H' := match drop with
    | none => H
    | some g => H.filter (fun ev => decide (ev.2 ≠ g))
  let srcs := matchingSources eval s H' q
  (srcs.length, (distinctIds srcs).length)

def readTopology (eval : Nat → Nat → Option Nat) (T : List Nat) (H : List Event) (q : Nat) (drop : Option Nat) :
    List (Nat × Nat) :=
  T.map (fun s => readSlot eval s H q drop)

def refTopology (eval : Nat → Nat → Option Nat) (T : List Nat) (H : List Event) (q : Nat) (drop : Option Nat) :
    List (Nat × Nat) :=
  T.map (fun s => refSlot eval s H q drop)

private theorem matchingSources_filter_snd (eval : Nat → Nat → Option Nat) (s : Nat)
    (H : List Event) (q g : Nat) :
    (matchingSources eval s H q).filter (fun src => decide (src ≠ g)) =
      matchingSources eval s (H.filter (fun ev => decide (ev.2 ≠ g))) q := by
  simp only [matchingSources]
  cases eval s q with
  | none => rfl
  | some k =>
    dsimp only
    induction H with
    | nil => rfl
    | cons ev rest ih =>
      simp only [List.filter_cons]
      cases hkk : decide (eval s ev.1 = some k) <;> cases hkg : decide (ev.2 ≠ g)
      · simp only [Bool.false_eq_true, ↓reduceIte, ih]
      · simp only [Bool.false_eq_true, ↓reduceIte, List.filter_cons, hkk, ih]
      · simp only [↓reduceIte, Bool.false_eq_true, List.map_cons, List.filter_cons, hkg, ih]
      · simp only [↓reduceIte, List.map_cons, List.filter_cons, hkk, hkg, ih]

theorem dynSlotLoboExact (eval : Nat → Nat → Option Nat) (s : Nat) (H : List Event)
    (q : Nat) (drop : Option Nat) :
    readSlot eval s H q drop = refSlot eval s H q drop := by
  simp only [readSlot, refSlot, exactCellLobo]
  cases drop with
  | none => rfl
  | some g =>
    simp only [refTotal, refBlocks, matchingSources_filter_snd]

theorem dynTopologyLoboExact (eval : Nat → Nat → Option Nat) (T : List Nat) (H : List Event)
    (q : Nat) (drop : Option Nat) :
    readTopology eval T H q drop = refTopology eval T H q drop := by
  simp only [readTopology, refTopology]
  induction T with
  | nil => rfl
  | cons s rest _ =>
    simp only [List.map_cons, dynSlotLoboExact]

/-- Pruned or inactive schemas (`s ∉ T`) have ZERO effect on topology readout. -/
theorem schemaLocality (eval1 eval2 : Nat → Nat → Option Nat) (T : List Nat)
    (H : List Event) (q : Nat) (drop : Option Nat)
    (hagree : ∀ s ∈ T, ∀ w, eval1 s w = eval2 s w) :
    readTopology eval1 T H q drop = readTopology eval2 T H q drop := by
  simp only [readTopology]
  induction T with
  | nil => rfl
  | cons s rest ih =>
    have hs : ∀ w, eval1 s w = eval2 s w := hagree s (by simp)
    have hrest : ∀ u ∈ rest, ∀ w, eval1 u w = eval2 u w :=
      fun u hu => hagree u (List.mem_cons_of_mem _ hu)
    have hslot : readSlot eval1 s H q drop = readSlot eval2 s H q drop := by
      simp only [readSlot, matchingSources]
      have hq : eval1 s q = eval2 s q := hs q
      rw [hq]
      cases eval2 s q with
      | none => rfl
      | some k =>
        dsimp only
        have hf : H.filter (fun ev => decide (eval1 s ev.1 = some k)) =
                  H.filter (fun ev => decide (eval2 s ev.1 = some k)) := by
          congr 1; funext ev; simp only [hs ev.1]
        rw [hf]
    simp only [List.map_cons, hslot, ih hrest]

/-! ## 3. Autonomous neurogenesis, synaptic pruning, and O(1) budget bounds -/

def MAX_SLOTS : Nat := 20

def validTopo (T : List Nat) : Prop :=
  T.length ≤ MAX_SLOTS ∧ T.Nodup

def growStep (T : List Nat) (cand : Option Nat) : List Nat :=
  match cand with
  | none => T
  | some s =>
    if T.length < MAX_SLOTS ∧ s ∉ T then s :: T else T

def growLoop (fuel : Nat) (propose : List Nat → Option Nat) (T : List Nat) : List Nat :=
  match fuel with
  | 0 => T
  | f + 1 => growLoop f propose (growStep T (propose T))

def pruneStep (T : List Nat) (dropCand : Option Nat) : List Nat :=
  match dropCand with
  | none => T
  | some s => T.erase s

def pruneLoop (fuel : Nat) (pickPrune : List Nat → Option Nat) (T : List Nat) : List Nat :=
  match fuel with
  | 0 => T
  | f + 1 => pruneLoop f pickPrune (pruneStep T (pickPrune T))

theorem tabulaRasaValid : validTopo [] := by
  refine ⟨by decide, List.nodup_nil⟩

theorem growStep_valid (T : List Nat) (cand : Option Nat) (hv : validTopo T) :
    validTopo (growStep T cand) := by
  cases cand with
  | none => exact hv
  | some s =>
    simp only [growStep]
    by_cases h : T.length < MAX_SLOTS ∧ s ∉ T
    · rw [ite_eq_left h]
      exact ⟨by simp only [List.length_cons]; omega, List.nodup_cons.mpr ⟨h.2, hv.2⟩⟩
    · rw [ite_eq_right h]
      exact hv

theorem growLoop_valid (fuel : Nat) (propose : List Nat → Option Nat) (T : List Nat)
    (hv : validTopo T) : validTopo (growLoop fuel propose T) := by
  induction fuel generalizing T with
  | zero => exact hv
  | succ f ih => exact ih _ (growStep_valid T (propose T) hv)

private theorem length_erase_le (T : List Nat) (s : Nat) :
    (T.erase s).length ≤ T.length := by
  induction T with
  | nil => simp
  | cons a rest ih =>
    simp only [List.erase_cons]
    cases a == s
    · simp only [Bool.false_eq_true, ↓reduceIte, List.length_cons]; omega
    · simp only [↓reduceIte, List.length_cons]; omega

theorem pruneStep_valid (T : List Nat) (dropCand : Option Nat) (hv : validTopo T) :
    validTopo (pruneStep T dropCand) ∧ (pruneStep T dropCand).length ≤ T.length := by
  cases dropCand with
  | none => exact ⟨hv, Nat.le_refl _⟩
  | some s =>
    simp only [pruneStep]
    have hle := length_erase_le T s
    exact ⟨⟨Nat.le_trans hle hv.1, List.Nodup.erase s hv.2⟩, hle⟩

theorem pruneLoop_valid (fuel : Nat) (pickPrune : List Nat → Option Nat) (T : List Nat)
    (hv : validTopo T) :
    validTopo (pruneLoop fuel pickPrune T) ∧ (pruneLoop fuel pickPrune T).length ≤ T.length := by
  induction fuel generalizing T with
  | zero => exact ⟨hv, Nat.le_refl _⟩
  | succ f ih =>
    have ⟨hv1, hle1⟩ := pruneStep_valid T (pickPrune T) hv
    have ⟨hv2, hle2⟩ := ih _ hv1
    exact ⟨hv2, Nat.le_trans hle2 hle1⟩

theorem neurogenesisEndToEndBound (f1 f2 : Nat)
    (propose : List Nat → Option Nat) (pickPrune : List Nat → Option Nat) :
    validTopo (pruneLoop f2 pickPrune (growLoop f1 propose [])) :=
  (pruneLoop_valid f2 pickPrune _ (growLoop_valid f1 propose [] tabulaRasaValid)).1

/-! ## 4. O(1) bounded local inference work (zero quadratic attention) -/

def UNIT : Nat := 1000000

inductive Tree where
  | leaf (correct total : Nat)
  | branch (feat cut : Nat) (lo hi : Tree)

def validTree : Tree → Prop
  | .leaf c t => c ≤ t
  | .branch _ _ lo hi => validTree lo ∧ validTree hi

def fire (t : Tree) (row : Nat → Nat) : Nat :=
  match t with
  | .leaf c tot => (c + 1) * UNIT / (tot + 2)
  | .branch f cut lo hi => if row f ≤ cut then fire lo row else fire hi row

def steps (t : Tree) (row : Nat → Nat) : Nat :=
  match t with
  | .leaf _ _ => 0
  | .branch f cut lo hi => 1 + if row f ≤ cut then steps lo row else steps hi row

def depth : Tree → Nat
  | .leaf _ _ => 0
  | .branch _ _ lo hi => 1 + max (depth lo) (depth hi)

theorem treeBoundedWork (t : Tree) (row : Nat → Nat) : steps t row ≤ depth t := by
  induction t with
  | leaf _ _ => simp [steps, depth]
  | branch _ _ lo hi ihlo ihhi =>
    simp only [steps, depth]
    split
    · have := Nat.le_max_left (depth lo) (depth hi); omega
    · have := Nat.le_max_right (depth lo) (depth hi); omega

def forestSteps (ts : List Tree) (row : Nat → Nat) : Nat :=
  ts.foldl (fun acc t => acc + steps t row) 0

private theorem forestSteps_le (ts : List Tree) (D : Nat) (row : Nat → Nat) (acc : Nat)
    (hd : ∀ t ∈ ts, depth t ≤ D) :
    ts.foldl (fun a t => a + steps t row) acc ≤ acc + ts.length * D := by
  induction ts generalizing acc with
  | nil => simp
  | cons t rest ih =>
    simp only [List.foldl_cons, List.length_cons]
    have ht : steps t row ≤ D := Nat.le_trans (treeBoundedWork t row) (hd t (by simp))
    have hrest := ih (acc + steps t row) (fun u hu => hd u (List.mem_cons_of_mem _ hu))
    have hmul : (rest.length + 1) * D = rest.length * D + D := Nat.succ_mul _ _
    omega

/-- Total local per-window work (memory slot reads + 4 candidate forest traversals)
    is strictly O(1), bounded by `MAX_SLOTS + 4 * |ts| * D`, independent of
    training corpus size N and document/sequence length L. -/
theorem boundedQueryWork03 (T : List Nat) (ts : List Tree) (D : Nat)
    (r0 r1 r2 r3 : Nat → Nat) (hv : validTopo T) (hd : ∀ t ∈ ts, depth t ≤ D) :
    T.length + forestSteps ts r0 + forestSteps ts r1 + forestSteps ts r2 + forestSteps ts r3 ≤
      MAX_SLOTS + 4 * (ts.length * D) := by
  have h0 : forestSteps ts r0 ≤ ts.length * D := by simpa [forestSteps] using forestSteps_le ts D r0 0 hd
  have h1 : forestSteps ts r1 ≤ ts.length * D := by simpa [forestSteps] using forestSteps_le ts D r1 0 hd
  have h2 : forestSteps ts r2 ≤ ts.length * D := by simpa [forestSteps] using forestSteps_le ts D r2 0 hd
  have h3 : forestSteps ts r3 ≤ ts.length * D := by simpa [forestSteps] using forestSteps_le ts D r3 0 hd
  have hT : T.length ≤ MAX_SLOTS := hv.1
  omega

theorem trustLtUnit (t : Tree) (row : Nat → Nat) (hv : validTree t) :
    fire t row < UNIT := by
  induction t with
  | leaf c tot =>
    simp only [fire, validTree] at hv ⊢
    have h1 : c + 1 < tot + 2 := by omega
    have hu : 0 < UNIT := by decide
    exact Nat.div_lt_of_lt_mul (Nat.mul_lt_mul_of_pos_right h1 hu)
  | branch _ _ lo hi ihlo ihhi =>
    simp only [fire]
    split
    · exact ihlo hv.1
    · exact ihhi hv.2

-- Executable sanity checks
example : (growStep (List.range MAX_SLOTS) (some 99)).length = MAX_SLOTS := by decide
example : (growStep [3, 5] (some 3)).length = 2 := by decide
example : (pruneStep [3, 5, 7] (some 5)) = [3, 7] := by decide
example : readOmit (learnAll [4, 4, 4]) (some 4) = (0, 0) := by decide

#print axioms exactCellLobo
#print axioms dynSlotLoboExact
#print axioms dynTopologyLoboExact
#print axioms schemaLocality
#print axioms tabulaRasaValid
#print axioms growStep_valid
#print axioms growLoop_valid
#print axioms pruneStep_valid
#print axioms pruneLoop_valid
#print axioms neurogenesisEndToEndBound
#print axioms treeBoundedWork
#print axioms boundedQueryWork03
#print axioms trustLtUnit
end Alana03
