/- ALANA 0.2. Formal verification of:
   1. Exact leave-one-block-out (LOBO) hit-count and distinct-block memory subtraction,
      plus single-block vulnerability and multi-block resilience.
   2. Discrete threshold-circuit (decision tree & unweighted forest) bounded work,
      strict trust range, and feature-locality (no label or document-ID leakage).
   3. Deterministic top-k selective abstention (`keep`) exact cardinality,
      threshold optimality, and arrival-order tie-breaking.
   Zero Mathlib dependencies; pure Lean 4 core. -/
namespace Alana02

/-! ## 1. Leave-one-block-out categorical memory -/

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
    · have h0 := countId_eq_zero_iff.mpr hmem
      omega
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
        have := mem_distinctIds.mp h1
        simpa using this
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

theorem exactLoboTotal (xs : List Nat) (drop : Option Nat) :
    (readOmit (learnAll xs) drop).1 = refTotal xs drop := by
  have inv := learnAll_inv xs
  cases drop with
  | none => exact inv.htot
  | some g =>
    simp only [readOmit, refTotal, inv.htot, inv.hby]
    have hsplit := filter_split_length xs g
    omega

theorem exactLoboBlocks (xs : List Nat) (drop : Option Nat) :
    (readOmit (learnAll xs) drop).2 = refBlocks xs drop := by
  have inv := learnAll_inv xs
  cases drop with
  | none => exact inv.hblk
  | some g =>
    simp only [readOmit, refBlocks, inv.hblk, inv.hby]
    have hlen := distinctIds_filter_ne_length xs g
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

theorem distinct_le_total (xs : List Nat) : (distinctIds xs).length ≤ xs.length := by
  induction xs with
  | nil => simp [distinctIds]
  | cons a xs ih =>
    simp only [distinctIds, List.length_cons]
    by_cases h : a ∈ distinctIds xs
    · simp only [h, ↓reduceIte]; omega
    · simp only [h, ↓reduceIte, List.length_cons]; omega

theorem blocks_le_total (xs : List Nat) (drop : Option Nat) :
    (readOmit (learnAll xs) drop).2 ≤ (readOmit (learnAll xs) drop).1 := by
  rw [exactLoboTotal, exactLoboBlocks]
  cases drop with
  | none => exact distinct_le_total xs
  | some g => exact distinct_le_total _

theorem singleBlockVulnerability (xs : List Nat) (g : Nat)
    (h1 : (readOmit (learnAll xs) none).2 = 1) (hmem : g ∈ xs) :
    (readOmit (learnAll xs) (some g)).2 = 0 ∧ (readOmit (learnAll xs) (some g)).1 = 0 := by
  have inv := learnAll_inv xs
  have hblk0 : (readOmit (learnAll xs) (some g)).2 = 0 := by
    rw [exactLoboBlocks]
    simp only [refBlocks]
    have hlen := distinctIds_filter_ne_length xs g
    simp only [hmem, ↓reduceIte] at hlen
    have hnone : (distinctIds xs).length = 1 := by
      simpa [readOmit, inv.hblk] using h1
    omega
  refine ⟨hblk0, ?_⟩
  rw [exactLoboTotal]
  simp only [refTotal]
  have hfilt0 : (distinctIds (xs.filter (fun s => decide (s ≠ g)))).length = 0 := by
    simpa [exactLoboBlocks, refBlocks] using hblk0
  cases hf : xs.filter (fun s => decide (s ≠ g)) with
  | nil => rfl
  | cons a rest =>
    have ha : a ∈ distinctIds (a :: rest) := mem_distinctIds.mpr (by simp)
    rw [hf] at hfilt0
    have hnil : distinctIds (a :: rest) = [] := List.eq_nil_of_length_eq_zero hfilt0
    rw [hnil] at ha
    cases ha

theorem multiBlockResilience (xs : List Nat) (g : Nat)
    (h2 : (readOmit (learnAll xs) none).2 ≥ 2) :
    (readOmit (learnAll xs) (some g)).2 ≥ 1 ∧ (readOmit (learnAll xs) (some g)).1 ≥ 1 := by
  have inv := learnAll_inv xs
  have hnone : (distinctIds xs).length ≥ 2 := by
    simpa [readOmit, inv.hblk] using h2
  have hblk : (readOmit (learnAll xs) (some g)).2 ≥ 1 := by
    rw [exactLoboBlocks]
    simp only [refBlocks]
    have hlen := distinctIds_filter_ne_length xs g
    by_cases hmem : g ∈ xs <;> simp only [hmem, ↓reduceIte] at hlen <;> omega
  have hle := blocks_le_total xs (some g)
  exact ⟨hblk, Nat.le_trans hblk hle⟩

/-! ## 2. Discrete threshold circuits and unweighted trust forests -/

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

def usedFeats : Tree → List Nat
  | .leaf _ _ => []
  | .branch f _ lo hi => f :: (usedFeats lo ++ usedFeats hi)

theorem boundedWork (t : Tree) (row : Nat → Nat) :
    steps t row ≤ depth t := by
  induction t with
  | leaf c tot => simp [steps, depth]
  | branch f cut lo hi ihlo ihhi =>
    simp only [steps, depth]
    split
    · have : depth lo ≤ max (depth lo) (depth hi) := Nat.le_max_left _ _
      omega
    · have : depth hi ≤ max (depth lo) (depth hi) := Nat.le_max_right _ _
      omega

theorem trustLtUnit (t : Tree) (row : Nat → Nat) (hv : validTree t) :
    fire t row < UNIT := by
  induction t with
  | leaf c tot =>
    simp only [fire, validTree] at hv ⊢
    have hnum : (c + 1) * UNIT < (tot + 2) * UNIT := by
      have h1 : c + 1 < tot + 2 := by omega
      have hu : 0 < UNIT := by decide
      exact Nat.mul_lt_mul_of_pos_right h1 hu
    exact Nat.div_lt_of_lt_mul hnum
  | branch f cut lo hi ihlo ihhi =>
    simp only [fire]
    split
    · exact ihlo hv.1
    · exact ihhi hv.2

theorem featureLocality (t : Tree) (r1 r2 : Nat → Nat)
    (heq : ∀ f ∈ usedFeats t, r1 f = r2 f) :
    fire t r1 = fire t r2 := by
  induction t with
  | leaf c tot => rfl
  | branch f cut lo hi ihlo ihhi =>
    have hf : r1 f = r2 f := heq f (by simp [usedFeats])
    have hlo : ∀ g ∈ usedFeats lo, r1 g = r2 g :=
      fun g hg => heq g (by simp [usedFeats, hg])
    have hhi : ∀ g ∈ usedFeats hi, r1 g = r2 g :=
      fun g hg => heq g (by simp [usedFeats, hg])
    simp only [fire, hf]
    split
    · exact ihlo hlo
    · exact ihhi hhi

def forestSum (ts : List Tree) (row : Nat → Nat) : Nat :=
  ts.foldl (fun acc t => acc + fire t row) 0

def forestTrust (ts : List Tree) (row : Nat → Nat) : Nat :=
  forestSum ts row / ts.length

private theorem forestSum_lt (ts : List Tree) (row : Nat → Nat) (acc : Nat)
    (hv : ∀ t ∈ ts, validTree t) :
    ts.foldl (fun a t => a + fire t row) acc ≤ acc + ts.length * (UNIT - 1) := by
  induction ts generalizing acc with
  | nil => simp
  | cons t ts ih =>
    simp only [List.foldl_cons, List.length_cons]
    have ht : fire t row ≤ UNIT - 1 := by
      have hlt := trustLtUnit t row (hv t (by simp))
      omega
    have hrest := ih (acc + fire t row) (fun u hu => hv u (List.mem_cons_of_mem _ hu))
    have hmul : (ts.length + 1) * (UNIT - 1) = ts.length * (UNIT - 1) + (UNIT - 1) :=
      Nat.succ_mul _ _
    omega

theorem forestRange (ts : List Tree) (row : Nat → Nat)
    (hne : ts ≠ []) (hv : ∀ t ∈ ts, validTree t) :
    forestTrust ts row < UNIT := by
  have hlen : 0 < ts.length := by
    cases ts with
    | nil => contradiction
    | cons _ _ => simp
  have hsum := forestSum_lt ts row 0 hv
  simp only [Nat.zero_add] at hsum
  have hlt : forestSum ts row < ts.length * UNIT := by
    have hu : UNIT - 1 < UNIT := by decide
    have h1 : ts.length * (UNIT - 1) < ts.length * UNIT :=
      Nat.mul_lt_mul_of_pos_left hu hlen
    exact Nat.lt_of_le_of_lt hsum h1
  exact Nat.div_lt_of_lt_mul hlt

def trustMargin (s0 s1 s2 s3 : Nat) : Nat :=
  let hi := max (max s0 s1) (max s2 s3)
  let second :=
    if s0 = hi then max s1 (max s2 s3)
    else if s1 = hi then max s0 (max s2 s3)
    else if s2 = hi then max s0 (max s1 s3)
    else max s0 (max s1 s2)
  hi - second

theorem marginLtUnit (s0 s1 s2 s3 : Nat)
    (h0 : s0 < UNIT) (h1 : s1 < UNIT) (h2 : s2 < UNIT) (h3 : s3 < UNIT) :
    trustMargin s0 s1 s2 s3 < UNIT := by
  simp only [trustMargin]
  omega

theorem marginZeroOnTie (s0 s1 s2 s3 : Nat)
    (htie : s0 = s1 ∧ s0 ≥ s2 ∧ s0 ≥ s3) :
    trustMargin s0 s1 s2 s3 = 0 := by
  have hhi : max (max s0 s1) (max s2 s3) = s0 := by omega
  simp only [trustMargin, hhi, ↓reduceIte]
  omega

/-! ## 3. Deterministic top-k selective abstention (`keep`) -/

def betterIdx (scores : List Nat) (i j : Nat) : Bool :=
  let si := scores.getD i 0
  let sj := scores.getD j 0
  decide (si > sj ∨ (si = sj ∧ i < j))

def rankCount (scores : List Nat) (i : Nat) : Nat :=
  ((List.range scores.length).filter (fun j => betterIdx scores j i)).length

def keepMask (scores : List Nat) (k : Nat) : List Bool :=
  (List.range scores.length).map (fun i => decide (rankCount scores i < k))

def countTrue (bs : List Bool) : Nat :=
  (bs.filter id).length

theorem keepLength (scores : List Nat) (k : Nat) :
    (keepMask scores k).length = scores.length := by
  simp [keepMask]

private theorem betterIdx_trans (scores : List Nat) {a b c : Nat}
    (hab : betterIdx scores a b = true) (hbc : betterIdx scores b c = true) :
    betterIdx scores a c = true := by
  simp only [betterIdx, decide_eq_true_eq] at hab hbc ⊢
  omega

private theorem betterIdx_irrefl (scores : List Nat) (a : Nat) :
    betterIdx scores a a = false := by
  simp [betterIdx]

private theorem betterIdx_total (scores : List Nat) {a b : Nat} (hne : a ≠ b) :
    betterIdx scores a b = true ∨ betterIdx scores b a = true := by
  simp only [betterIdx, decide_eq_true_eq]
  omega

private theorem rankCount_lt_of_better (scores : List Nat) {i j : Nat}
    (hi : i < scores.length) (hbet : betterIdx scores i j = true) :
    rankCount scores i < rankCount scores j := by
  simp only [rankCount]
  let p := fun x => betterIdx scores x i
  let q := fun x => betterIdx scores x j
  have hsub : ∀ x ∈ List.range scores.length, p x = true → q x = true := by
    intro x _ hx
    exact betterIdx_trans scores hx hbet
  have hi_mem : i ∈ List.range scores.length := List.mem_range.mpr hi
  have hi_not_p : p i = false := betterIdx_irrefl scores i
  have hi_q : q i = true := hbet
  suffices ∀ (L : List Nat), L.Nodup → (∀ x ∈ L, p x = true → q x = true) →
      (L.filter p).length ≤ (L.filter q).length ∧
      (∀ w ∈ L, p w = false → q w = true → (L.filter p).length < (L.filter q).length) by
    exact (this (List.range scores.length) List.nodup_range hsub).2 i hi_mem hi_not_p hi_q
  intro L hnd hsubL
  induction L with
  | nil => simp
  | cons a rest ih =>
    have hnd_rest : rest.Nodup := (List.nodup_cons.mp hnd).2
    have hsub_rest : ∀ x ∈ rest, p x = true → q x = true :=
      fun x hx => hsubL x (List.mem_cons_of_mem _ hx)
    have ⟨hle, hlt⟩ := ih hnd_rest hsub_rest
    constructor
    · simp only [List.filter_cons]
      cases hp : p a
      · cases hq : q a <;> simp <;> omega
      · have hq : q a = true := hsubL a (by simp) hp
        simp [hq]; omega
    · intro w hw hpw hqw
      simp only [List.filter_cons]
      cases hw with
      | head =>
        simp [hpw, hqw]; omega
      | tail _ hwr =>
        have hstrict := hlt w hwr hpw hqw
        cases hp : p a
        · cases hq : q a <;> simp <;> omega
        · have hq : q a = true := hsubL a (by simp) hp
          simp [hq]; omega

private theorem rankCount_lt_len (scores : List Nat) {i : Nat} (hi : i < scores.length) :
    rankCount scores i < scores.length := by
  simp only [rankCount]
  have hi_mem : i ∈ List.range scores.length := List.mem_range.mpr hi
  have hi_false : betterIdx scores i i = false := betterIdx_irrefl scores i
  suffices ∀ (L : List Nat) (f : Nat → Bool), (∃ w ∈ L, f w = false) → (L.filter f).length < L.length by
    have := this (List.range scores.length) (fun j => betterIdx scores j i) ⟨i, hi_mem, hi_false⟩
    simpa using this
  intro L f ⟨w, hw, hfw⟩
  induction L with
  | nil => cases hw
  | cons a rest ih =>
    simp only [List.filter_cons, List.length_cons]
    cases hw with
    | head =>
      simp only [hfw, Bool.false_eq_true, ↓reduceIte]
      have hle := List.length_filter_le f rest
      omega
    | tail _ hwr =>
      have hlt := ih hwr
      cases f a <;> simp only [↓reduceIte, Bool.false_eq_true, List.length_cons] <;> omega

private theorem rankCount_inj (scores : List Nat) {i j : Nat}
    (hi : i < scores.length) (hj : j < scores.length)
    (heq : rankCount scores i = rankCount scores j) : i = j := by
  by_cases hne : i = j
  · exact hne
  · cases betterIdx_total scores hne with
    | inl h =>
      have := rankCount_lt_of_better scores hi h; omega
    | inr h =>
      have := rankCount_lt_of_better scores hj h; omega

private theorem nodup_map_inj {α β : Type} (f : α → β) :
    ∀ {L : List α}, L.Nodup → (∀ a ∈ L, ∀ b ∈ L, f a = f b → a = b) → (L.map f).Nodup
  | [], _, _ => List.nodup_nil
  | a :: rest, hnd, hinj => by
    have ha_not : a ∉ rest := (List.nodup_cons.mp hnd).1
    have hnd_rest : rest.Nodup := (List.nodup_cons.mp hnd).2
    have hih := nodup_map_inj f hnd_rest (fun x hx y hy h =>
      hinj x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy) h)
    refine List.nodup_cons.mpr ⟨?_, hih⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨b, hb, hfb⟩
    have heq := hinj b (List.mem_cons_of_mem _ hb) a (by simp) hfb
    subst heq
    exact ha_not hb

private theorem nodup_filter_list {α : Type} (p : α → Bool) :
    ∀ {L : List α}, L.Nodup → (L.filter p).Nodup
  | [], _ => List.nodup_nil
  | a :: rest, hnd => by
    have ha_not : a ∉ rest := (List.nodup_cons.mp hnd).1
    have hnd_rest : rest.Nodup := (List.nodup_cons.mp hnd).2
    have hih := nodup_filter_list p hnd_rest
    simp only [List.filter_cons]
    cases p a
    · exact hih
    · refine List.nodup_cons.mpr ⟨?_, hih⟩
      intro hmem
      exact ha_not (List.mem_filter.mp hmem).1

private theorem length_erase_succ {L : List Nat} {a : Nat} (h : a ∈ L) :
    (L.erase a).length + 1 = L.length := by
  induction L with
  | nil => cases h
  | cons x rest ih =>
    simp only [List.erase_cons]
    by_cases hxa : x == a
    · simp [hxa]
    · have hne : x ≠ a := by
        intro e; subst e; simp at hxa
      have ha_rest : a ∈ rest := by
        cases h with
        | head => exact False.elim (hne rfl)
        | tail _ hr => exact hr
      simp only [hxa, Bool.false_eq_true, ↓reduceIte, List.length_cons]
      have := ih ha_rest
      omega

private theorem rankCount_bijection_card (scores : List Nat) (k : Nat) (hk : k ≤ scores.length) :
    ((List.range scores.length).filter (fun i => decide (rankCount scores i < k))).length = k := by
  let n := scores.length
  let f := rankCount scores
  have hlt_n : ∀ i ∈ List.range n, f i < n := fun i hi => rankCount_lt_len scores (List.mem_range.mp hi)
  have hinj : ∀ a ∈ List.range n, ∀ b ∈ List.range n, f a = f b → a = b :=
    fun a ha b hb h => rankCount_inj scores (List.mem_range.mp ha) (List.mem_range.mp hb) h
  let img := (List.range n).map f
  have himg_len : img.length = n := by simp [img]
  have himg_nd : img.Nodup := nodup_map_inj f List.nodup_range hinj
  have hsub_all : ∀ r ∈ img, r ∈ List.range n := by
    intro r hr
    rcases List.mem_map.mp hr with ⟨i, hi, rfl⟩
    exact List.mem_range.mpr (hlt_n i hi)
  have hsurj : ∀ r < n, r ∈ img := by
    have hcard : ∀ (A B : List Nat), A.Nodup → B.Nodup → (∀ x ∈ A, x ∈ B) →
        A.length ≤ B.length ∧ (A.length = B.length → ∀ x ∈ B, x ∈ A) := by
      intro A
      induction A with
      | nil =>
        intro B _ _ _
        refine ⟨Nat.zero_le _, ?_⟩
        intro hlen x hx
        have hBnil : B = [] := List.eq_nil_of_length_eq_zero hlen.symm
        rw [hBnil] at hx; cases hx
      | cons a rest ih =>
        intro B hndA hndB hsub
        have ha_not : a ∉ rest := (List.nodup_cons.mp hndA).1
        have hnd_rest : rest.Nodup := (List.nodup_cons.mp hndA).2
        have ha_B : a ∈ B := hsub a (by simp)
        let B' := B.erase a
        have hndB' : B'.Nodup := List.Nodup.erase a hndB
        have hlenB' : B'.length + 1 = B.length := length_erase_succ ha_B
        have hsub' : ∀ x ∈ rest, x ∈ B' := by
          intro x hx
          have hne : x ≠ a := fun h => ha_not (h ▸ hx)
          exact (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem _ hx))
        have ⟨hle', heq'⟩ := ih B' hnd_rest hndB' hsub'
        refine ⟨by simp only [List.length_cons]; omega, ?_⟩
        intro hlen x hx
        by_cases hxa : x = a
        · subst hxa; simp
        · have hxB' : x ∈ B' := (List.mem_erase_of_ne hxa).mpr hx
          have hlen' : rest.length = B'.length := by simp only [List.length_cons] at hlen; omega
          exact List.mem_cons_of_mem _ (heq' hlen' x hxB')
    have hmem_fn := (hcard img (List.range n) himg_nd List.nodup_range hsub_all).2 (by simp [himg_len])
    intro r hr
    exact hmem_fn r (List.mem_range.mpr hr)
  let subImg := img.filter (fun r => decide (r < k))
  have hsubImg_len : subImg.length = ((List.range n).filter (fun i => decide (f i < k))).length := by
    simp only [subImg, img, List.filter_map, List.length_map]
    rfl
  rw [← hsubImg_len]
  have hnd_sub : subImg.Nodup := nodup_filter_list _ himg_nd
  have h1 : ∀ r ∈ subImg, r ∈ List.range k := by
    intro r hr
    exact List.mem_range.mpr (of_decide_eq_true (List.mem_filter.mp hr).2)
  have h2 : ∀ r ∈ List.range k, r ∈ subImg := by
    intro r hr
    have hrk : r < k := List.mem_range.mp hr
    exact List.mem_filter.mpr ⟨hsurj r (Nat.lt_of_lt_of_le hrk hk), decide_eq_true hrk⟩
  have hle_fn : ∀ (A B : List Nat), A.Nodup → (∀ x ∈ A, x ∈ B) → A.length ≤ B.length := by
    intro A
    induction A with
    | nil => intro B _ _; exact Nat.zero_le _
    | cons a rest ih =>
      intro B hndA hsub
      have ha_not : a ∉ rest := (List.nodup_cons.mp hndA).1
      have ha_B : a ∈ B := hsub a (by simp)
      have hlenB : (B.erase a).length + 1 = B.length := length_erase_succ ha_B
      have hsub' : ∀ x ∈ rest, x ∈ B.erase a := by
        intro x hx
        have hne : x ≠ a := fun h => ha_not (h ▸ hx)
        exact (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem _ hx))
      have := ih (B.erase a) (List.nodup_cons.mp hndA).2 hsub'
      simp only [List.length_cons]; omega
  have ha := hle_fn subImg (List.range k) hnd_sub h1
  have hb := hle_fn (List.range k) subImg List.nodup_range h2
  simp only [List.length_range] at ha hb
  omega

theorem keepExactQuota (scores : List Nat) (k : Nat) (hk : k ≤ scores.length) :
    countTrue (keepMask scores k) = k := by
  simp only [countTrue, keepMask]
  have h : (((List.range scores.length).map (fun i => decide (rankCount scores i < k))).filter id).length =
           ((List.range scores.length).filter (fun i => decide (rankCount scores i < k))).length := by
    induction (List.range scores.length) with
    | nil => simp
    | cons a rest ih =>
      simp only [List.map_cons, List.filter_cons, id_eq]
      cases decide (rankCount scores a < k) <;> simp [ih]
  rw [h]
  exact rankCount_bijection_card scores k hk

private theorem getD_keepMask (scores : List Nat) (k m : Nat) (hm : m < scores.length) :
    (keepMask scores k).getD m false = decide (rankCount scores m < k) := by
  simp only [keepMask, List.getD_eq_getElem?_getD]
  have hlt : m < ((List.range scores.length).map (fun x => decide (rankCount scores x < k))).length := by
    simp [hm]
  rw [List.getElem?_eq_getElem hlt]
  simp

theorem keepOptimalThreshold (scores : List Nat) (k i j : Nat)
    (hi : i < scores.length) (hj : j < scores.length)
    (hsel : (keepMask scores k).getD i false = true)
    (hrej : (keepMask scores k).getD j false = false) :
    scores.getD i 0 ≥ scores.getD j 0 := by
  rw [getD_keepMask scores k i hi] at hsel
  rw [getD_keepMask scores k j hj] at hrej
  have hri : rankCount scores i < k := of_decide_eq_true hsel
  have hrj : ¬ (rankCount scores j < k) := by
    intro hc; rw [decide_eq_true hc] at hrej; cases hrej
  by_cases hge : scores.getD i 0 ≥ scores.getD j 0
  · exact hge
  · have hbet : betterIdx scores j i = true := by
      simp only [betterIdx, decide_eq_true_eq]; omega
    have := rankCount_lt_of_better scores hj hbet
    omega

theorem keepStableTieBreak (scores : List Nat) (k i j : Nat)
    (hi : i < scores.length) (hj : j < scores.length)
    (hord : i < j) (htie : scores.getD i 0 = scores.getD j 0)
    (hselj : (keepMask scores k).getD j false = true) :
    (keepMask scores k).getD i false = true := by
  rw [getD_keepMask scores k j hj] at hselj
  rw [getD_keepMask scores k i hi]
  have hrj : rankCount scores j < k := of_decide_eq_true hselj
  have hbet : betterIdx scores i j = true := by
    simp only [betterIdx, decide_eq_true_eq]
    exact Or.inr ⟨htie, hord⟩
  have hri := rankCount_lt_of_better scores hi hbet
  exact decide_eq_true (Nat.lt_trans hri hrj)

private theorem countTrue_eq_filter_range (m : List Bool) :
    countTrue m = ((List.range m.length).filter (fun i => m.getD i false)).length := by
  suffices ∀ (k : Nat) (L : List Bool),
      countTrue L = ((List.range L.length).filter (fun i => L.getD i false)).length by
    exact this 0 m
  intro _ L
  induction L with
  | nil => simp [countTrue]
  | cons b rest ih =>
    simp only [countTrue, List.filter_cons, id_eq, List.length_cons] at ih ⊢
    rw [List.range_succ_eq_map, List.filter_cons, List.filter_map]
    simp only [List.getD_cons_zero]
    have hcomp : (fun i => (b :: rest).getD i false) ∘ Nat.succ = (fun i => rest.getD i false) := by
      funext i; simp [Function.comp]
    rw [hcomp]
    cases b <;> simp [ih]

private theorem mask_subset_eq {m1 m2 : List Bool}
    (hlen : m1.length = m2.length)
    (hcnt : countTrue m1 = countTrue m2)
    (hsub : ∀ i < m1.length, m1.getD i false = true → m2.getD i false = true) :
    m1 = m2 := by
  induction m1 generalizing m2 with
  | nil =>
    cases m2 with
    | nil => rfl
    | cons _ _ => simp at hlen
  | cons a r1 ih =>
    cases m2 with
    | nil => simp at hlen
    | cons b r2 =>
      simp only [List.length_cons] at hlen
      have hlen_r : r1.length = r2.length := by omega
      have hsub_r : ∀ i < r1.length, r1.getD i false = true → r2.getD i false = true := by
        intro i hi h1
        have := hsub (i + 1) (by simp; omega) (by simpa using h1)
        simpa using this
      have hcnt_le : ∀ (u v : List Bool), u.length = v.length →
          (∀ i < u.length, u.getD i false = true → v.getD i false = true) →
          countTrue u ≤ countTrue v := by
        intro u
        induction u with
        | nil => intro v _ _; simp [countTrue]
        | cons x rx ihu =>
          intro v hl hs
          cases v with
          | nil => simp at hl
          | cons y ry =>
            simp only [List.length_cons] at hl
            have hsr : ∀ i < rx.length, rx.getD i false = true → ry.getD i false = true := by
              intro i hi h1
              have := hs (i + 1) (by simp; omega) (by simpa using h1)
              simpa using this
            have hrec := ihu ry (by omega) hsr
            simp only [countTrue, List.filter_cons, id_eq] at hrec ⊢
            cases hx : x
            · cases y <;> simp <;> omega
            · have hy : y = true := by
                have := hs 0 (by simp) (by simp [hx])
                simpa using this
              simp [hy]; omega
      have hle_r := hcnt_le r1 r2 hlen_r hsub_r
      have hab : a = b := by
        cases ha : a
        · cases hb : b
          · rfl
          · simp only [countTrue, List.filter_cons, id_eq, ha, hb, Bool.false_eq_true,
              ↓reduceIte, List.length_cons] at hcnt
            simp only [countTrue] at hle_r
            omega
        · have hb : b = true := by
            have := hsub 0 (by simp) (by simp [ha])
            simpa using this
          exact hb.symm
      subst hab
      simp only [countTrue, List.filter_cons, id_eq] at hcnt
      have hcnt_r : countTrue r1 = countTrue r2 := by
        simp only [countTrue]
        cases a <;> simp at hcnt <;> omega
      rw [ih hlen_r hcnt_r hsub_r]

theorem keepUnique (scores : List Nat) (k : Nat) (m : List Bool)
    (hlen : m.length = scores.length)
    (hcnt : countTrue m = k)
    (hopt : ∀ i j, i < scores.length → j < scores.length →
      m.getD i false = true → m.getD j false = false → scores.getD i 0 ≥ scores.getD j 0)
    (htie : ∀ i j, i < scores.length → j < scores.length →
      i < j → scores.getD i 0 = scores.getD j 0 →
      m.getD j false = true → m.getD i false = true) :
    m = keepMask scores k := by
  have hk : k ≤ scores.length := by
    rw [← hcnt, ← hlen]
    exact List.length_filter_le id m
  have hkeep_len : (keepMask scores k).length = scores.length := keepLength scores k
  have hkeep_cnt : countTrue (keepMask scores k) = k := keepExactQuota scores k hk
  -- First show `m` is downward-closed under `betterIdx`: if `betterIdx i j` and `m[j]=true`, then `m[i]=true`.
  have hdown : ∀ i j, i < scores.length → j < scores.length →
      betterIdx scores i j = true → m.getD j false = true → m.getD i false = true := by
    intro i j hi hj hbet hmj
    simp only [betterIdx, decide_eq_true_eq] at hbet
    cases hmi : m.getD i false with
    | true => rfl
    | false =>
      cases hbet with
      | inl hgt =>
        have hge := hopt j i hj hi hmj hmi
        omega
      | inr hpair =>
        have htrue := htie i j hi hj hpair.2 hpair.1 hmj
        rw [hmi] at htrue
        cases htrue
  -- If `m[j] = true` then every `i` better than `j` has `m[i] = true`,
  -- so `rankCount scores j < countTrue m = k`!
  have hsub : ∀ j < m.length, m.getD j false = true → (keepMask scores k).getD j false = true := by
    intro j hj hmj
    have hj_s : j < scores.length := by omega
    rw [getD_keepMask scores k j hj_s]
    have hlt_k : rankCount scores j < k := by
      rw [← hcnt, countTrue_eq_filter_range, hlen]
      simp only [rankCount]
      let p := fun i => betterIdx scores i j
      let q := fun i => m.getD i false
      have hsub_pq : ∀ i ∈ List.range scores.length, p i = true → q i = true := by
        intro i hi hpi
        exact hdown i j (List.mem_range.mp hi) hj_s hpi hmj
      have hj_mem : j ∈ List.range scores.length := List.mem_range.mpr hj_s
      have hj_p : p j = false := betterIdx_irrefl scores j
      have hj_q : q j = true := hmj
      suffices ∀ (L : List Nat), (∀ x ∈ L, p x = true → q x = true) →
          (∀ w ∈ L, p w = false → q w = true → (L.filter p).length < (L.filter q).length) by
        exact this (List.range scores.length) hsub_pq j hj_mem hj_p hj_q
      intro L
      induction L with
      | nil => intro _ w hw; cases hw
      | cons a rest ih =>
        intro hs w hw hpw hqw
        have hs_r : ∀ x ∈ rest, p x = true → q x = true :=
          fun x hx => hs x (List.mem_cons_of_mem _ hx)
        have hle_r : ∀ (R : List Nat), (∀ x ∈ R, p x = true → q x = true) →
            (R.filter p).length ≤ (R.filter q).length := by
          intro R
          induction R with
          | nil => intro _; simp
          | cons u ru ihr =>
            intro hru
            have hrec := ihr (fun x hx => hru x (List.mem_cons_of_mem _ hx))
            simp only [List.filter_cons]
            cases hpu : p u
            · cases q u <;> simp <;> omega
            · have hqu : q u = true := hru u (by simp) hpu
              simp [hqu]; omega
        simp only [List.filter_cons]
        cases hw with
        | head =>
          have hle := hle_r rest hs_r
          simp [hpw, hqw]; omega
        | tail _ hwr =>
          have hlt := ih hs_r w hwr hpw hqw
          cases hpa : p a
          · cases q a <;> simp <;> omega
          · have hqa : q a = true := hs a (by simp) hpa
            simp [hqa]; omega
    exact decide_eq_true hlt_k
  exact mask_subset_eq (by omega) (by omega) hsub

-- Executable sanity checks
example : readOmit (learnAll [7, 7, 7]) (some 7) = (0, 0) := by decide
example : readOmit (learnAll [7, 7, 9]) (some 7) = (1, 1) := by decide
example : keepMask [50, 90, 50, 80] 3 = [true, true, false, true] := by decide

#print axioms exactLoboTotal
#print axioms exactLoboBlocks
#print axioms blocks_le_total
#print axioms singleBlockVulnerability
#print axioms multiBlockResilience
#print axioms boundedWork
#print axioms trustLtUnit
#print axioms featureLocality
#print axioms forestRange
#print axioms marginLtUnit
#print axioms marginZeroOnTie
#print axioms keepLength
#print axioms keepExactQuota
#print axioms keepOptimalThreshold
#print axioms keepStableTieBreak
#print axioms keepUnique
end Alana02
