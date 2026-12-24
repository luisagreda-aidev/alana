/-!
  ALANA 0.11 (Camino A) — Standalone Formal Verification in Lean 4.36.0 (Zero Mathlib, 0 sorryAx).
  Certifies 5 concrete architectural theorems for the 0-FLOPs Encyclopedic Discourse Planner,
  Bounded Pure-Integer Knowledge Base Retriever, and Verified Copy-Gated Multi-Sentence Realizer:
  1. `lowEvidenceForcesAbstain`: if integer retrieval score `< threshold` or entity-match / predicate
     support fails, the discourse controller strictly returns `Abstain` (never fabricates).
  2. `copyRealizerZeroFabrication`: every emitted factual clause in a grounded plan originates
     verbatim from an existing passage in the cited KB document.
  3. `planLengthBounded`: every generated discourse plan has at most `MAX_CLAUSES = 4` non-empty
     clauses (no infinite repetition loops).
  4. `creativeOutsideKbDeclined`: any query classified `OutOfScopeCreative` strictly routes to
     the honest capability boundary notice rather than unsupported factual citation.
  5. `encyclopedicRetrievalBoundedO1`: with bounded query terms (`<= 12`), bounded postings
     (`<= 64`), and bounded plan clauses (`<= 4`), total work per query is strictly bounded by
     constant `C = 812` (`<= Q * C` over `Q` queries).
-/

namespace Alana11

-- ============================================================================
-- Compile-Time Hard Constants Matching `alana11/src/{kb_index,planner}.rs`
-- ============================================================================

def MAX_QUERY_TERMS : Nat := 12
def MAX_POSTINGS    : Nat := 64
def MAX_CLAUSES     : Nat := 4

-- ============================================================================
-- Core Discrete Discourse & Knowledge Base Model
-- ============================================================================

inductive QueryIntent where
  | explainWhy
  | compareContrast
  | howToAdvice
  | defineAnalogy
  | summarizeDoc
  | defineFact
  | outOfScopeCreative
  | unanswerableTrick
  deriving DecidableEq, Repr

structure KbDoc where
  docId     : Nat
  sentences : List String
  deriving DecidableEq, Repr

structure CitedClause where
  docId      : Nat
  sectionIdx : Nat
  span       : String
  deriving DecidableEq, Repr

structure Evidence where
  topScore           : Nat
  minThreshold       : Nat
  entityMatched      : Bool
  predicateSupported : Bool
  deriving DecidableEq, Repr

inductive AbstainReason where
  | lowEvidenceScore
  | entityMismatch
  | missingPredicateEvidence
  | emptyVerifiedClauses
  | trickQuestionDetected
  deriving DecidableEq, Repr

inductive PlanOutcome where
  | grounded        (clauses : List CitedClause)
  | abstain         (reason  : AbstainReason)
  | declineCreative
  deriving DecidableEq, Repr

/-- Exact boolean copy-gate: checks that `c.span` is non-empty and appears verbatim
    inside the sentences of the cited document `c.docId` in `kb`. -/
def copyGateOk (kb : List KbDoc) (c : CitedClause) : Bool :=
  (!c.span.isEmpty) &&
  kb.any (fun d => d.docId == c.docId && d.sentences.any (fun s => s == c.span))

/-- Verified copy-gated realizer: keeps only copy-gate-verified non-empty spans
    and enforces the hard cap `MAX_CLAUSES = 4`. -/
def realizeGrounded (kb : List KbDoc) (candidates : List CitedClause) : List CitedClause :=
  (candidates.filter (copyGateOk kb)).take MAX_CLAUSES

/-- Top-level 0-FLOPs discourse controller matching `planner.rs`. -/
def planController
    (intent : QueryIntent)
    (ev : Evidence)
    (kb : List KbDoc)
    (candidates : List CitedClause) : PlanOutcome :=
  match intent with
  | QueryIntent.outOfScopeCreative => PlanOutcome.declineCreative
  | QueryIntent.unanswerableTrick  => PlanOutcome.abstain AbstainReason.trickQuestionDetected
  | _ =>
    if ev.topScore < ev.minThreshold then
      PlanOutcome.abstain AbstainReason.lowEvidenceScore
    else if !ev.entityMatched then
      PlanOutcome.abstain AbstainReason.entityMismatch
    else if !ev.predicateSupported then
      PlanOutcome.abstain AbstainReason.missingPredicateEvidence
    else
      let verified := realizeGrounded kb candidates
      if verified.isEmpty then
        PlanOutcome.abstain AbstainReason.emptyVerifiedClauses
      else
        PlanOutcome.grounded verified

-- ============================================================================
-- Helper Lemma: Boolean `copyGateOk` implies verbatim existential witness in KB
-- ============================================================================

theorem copyGateOk_sound (kb : List KbDoc) (c : CitedClause)
    (h : copyGateOk kb c = true) :
    (!c.span.isEmpty = true) ∧
    ∃ d ∈ kb, d.docId = c.docId ∧ c.span ∈ d.sentences := by
  unfold copyGateOk at h
  rw [Bool.and_eq_true] at h
  rcases h with ⟨hNonEmpty, hAnyDoc⟩
  refine ⟨hNonEmpty, ?_⟩
  rw [List.any_eq_true] at hAnyDoc
  rcases hAnyDoc with ⟨d, hdMem, hdPred⟩
  rw [Bool.and_eq_true] at hdPred
  rcases hdPred with ⟨hIdEq, hAnySent⟩
  rw [List.any_eq_true] at hAnySent
  rcases hAnySent with ⟨s, hsMem, hsEq⟩
  have hid : d.docId = c.docId := eq_of_beq hIdEq
  have hsp : s = c.span := eq_of_beq hsEq
  subst hsp
  exact ⟨d, hdMem, hid, hsMem⟩

-- ============================================================================
-- Theorem 1: Low Evidence or Failed Entity Match Strictly Forces Abstention
-- ============================================================================

/-- Theorem 1 (`lowEvidenceForcesAbstain`): for any non-creative query, if integer
    retrieval score `< minThreshold` OR entity-match fails (`entityMatched = false`)
    OR predicate support fails (`predicateSupported = false`), `planController`
    strictly returns `PlanOutcome.abstain _` and never emits a grounded answer. -/
theorem lowEvidenceForcesAbstain
    (intent : QueryIntent) (ev : Evidence) (kb : List KbDoc) (candidates : List CitedClause)
    (hNotCreative : intent ≠ QueryIntent.outOfScopeCreative)
    (hLow : ev.topScore < ev.minThreshold ∨ ev.entityMatched = false ∨ ev.predicateSupported = false) :
    ∃ r : AbstainReason, planController intent ev kb candidates = PlanOutcome.abstain r := by
  cases intent with
  | outOfScopeCreative => exact absurd rfl hNotCreative
  | unanswerableTrick  => exact ⟨AbstainReason.trickQuestionDetected, rfl⟩
  | explainWhy | compareContrast | howToAdvice | defineAnalogy | summarizeDoc | defineFact =>
    unfold planController
    dsimp only
    by_cases hScore : ev.topScore < ev.minThreshold
    · simp only [hScore, ↓reduceIte]
      exact ⟨AbstainReason.lowEvidenceScore, rfl⟩
    · simp only [hScore, ↓reduceIte]
      cases hEnt : ev.entityMatched with
      | false =>
        simp only [Bool.not_false, ↓reduceIte]
        exact ⟨AbstainReason.entityMismatch, rfl⟩
      | true =>
        simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases hPred : ev.predicateSupported with
        | false =>
          simp only [Bool.not_false, ↓reduceIte]
          exact ⟨AbstainReason.missingPredicateEvidence, rfl⟩
        | true =>
          rcases hLow with h1 | h2 | h3
          · exact absurd h1 hScore
          · rw [hEnt] at h2; cases h2
          · rw [hPred] at h3; cases h3

-- ============================================================================
-- Theorem 2: Verified Copy-Gated Realizer Guarantees Zero Fabrication
-- ============================================================================

/-- Theorem 2 (`copyRealizerZeroFabrication`): every clause emitted by `realizeGrounded`
    (and consequently every clause emitted inside `PlanOutcome.grounded` by `planController`)
    is non-empty and originates verbatim from an existing sentence in the cited KB document. -/
theorem copyRealizerZeroFabrication
    (kb : List KbDoc) (candidates : List CitedClause) (c : CitedClause)
    (hMem : c ∈ realizeGrounded kb candidates) :
    (!c.span.isEmpty = true) ∧
    ∃ d ∈ kb, d.docId = c.docId ∧ c.span ∈ d.sentences := by
  unfold realizeGrounded at hMem
  have hInFilter : c ∈ candidates.filter (copyGateOk kb) := List.mem_of_mem_take hMem
  have hGate : copyGateOk kb c = true := (List.mem_filter.mp hInFilter).2
  exact copyGateOk_sound kb c hGate

/-- Corollary 2b: End-to-end controller zero fabrication guarantee. -/
theorem controllerZeroFabrication
    (intent : QueryIntent) (ev : Evidence) (kb : List KbDoc)
    (candidates clauses : List CitedClause)
    (hOut : planController intent ev kb candidates = PlanOutcome.grounded clauses)
    (c : CitedClause) (hMem : c ∈ clauses) :
    (!c.span.isEmpty = true) ∧
    ∃ d ∈ kb, d.docId = c.docId ∧ c.span ∈ d.sentences := by
  cases intent with
  | outOfScopeCreative => simp [planController] at hOut
  | unanswerableTrick  => simp [planController] at hOut
  | explainWhy | compareContrast | howToAdvice | defineAnalogy | summarizeDoc | defineFact =>
    unfold planController at hOut
    dsimp only at hOut
    split at hOut
    · cases hOut
    · split at hOut
      · cases hOut
      · split at hOut
        · cases hOut
        · split at hOut
          · cases hOut
          · cases hOut
            exact copyRealizerZeroFabrication kb candidates c hMem

-- ============================================================================
-- Theorem 3: Bounded Discourse Plan Length (<= MAX_CLAUSES = 4, Non-Empty)
-- ============================================================================

/-- Theorem 3 (`planLengthBounded`): every realized discourse plan contains at most
    `MAX_CLAUSES = 4` clauses, and every clause in the plan is non-empty (eliminating
    unbounded generation or infinite repetition loops). -/
theorem planLengthBounded
    (kb : List KbDoc) (candidates : List CitedClause) :
    (realizeGrounded kb candidates).length ≤ MAX_CLAUSES ∧
    ∀ c ∈ realizeGrounded kb candidates, !c.span.isEmpty = true := by
  constructor
  · unfold realizeGrounded
    rw [List.length_take]
    exact Nat.min_le_left MAX_CLAUSES _
  · intro c hMem
    exact (copyRealizerZeroFabrication kb candidates c hMem).1

-- ============================================================================
-- Theorem 4: Creative Fiction Outside KB Strictly Declined
-- ============================================================================

/-- Theorem 4 (`creativeOutsideKbDeclined`): any query classified as `OutOfScopeCreative`
    strictly routes to `PlanOutcome.declineCreative` (honest capability boundary notice),
    never producing unsupported factual citations regardless of `ev`, `kb`, or `candidates`. -/
theorem creativeOutsideKbDeclined
    (ev : Evidence) (kb : List KbDoc) (candidates : List CitedClause) :
    planController QueryIntent.outOfScopeCreative ev kb candidates = PlanOutcome.declineCreative := by
  rfl

-- ============================================================================
-- Theorem 5: Strictly O(1) Per-Query & O(Q) Total Work (`encyclopedicRetrievalBoundedO1`)
-- ============================================================================

structure QueryBudget11 where
  queryTerms  : Nat
  maxPostings : Nat
  planClauses : Nat
  deriving DecidableEq, Repr

/-- Exact upper-bound integer operation counter per query:
    inverted-index posting scan `queryTerms * (1 + maxPostings)` plus
    clause planning and copy-gate verification `planClauses * 8`. -/
def queryWork11 (q : QueryBudget11) : Nat :=
  q.queryTerms * (1 + q.maxPostings) + q.planClauses * 8

def MAX_WORK_PER_QUERY_11 : Nat :=
  MAX_QUERY_TERMS * (1 + MAX_POSTINGS) + MAX_CLAUSES * 8

/-- Theorem 5 (`encyclopedicRetrievalBoundedO1`): with bounded query terms (`<= 12`),
    bounded postings per term (`<= 64`), and bounded plan clauses (`<= 4`), total work
    across `Q` queries is strictly `<= Q * MAX_WORK_PER_QUERY_11` (`<= Q * 812`),
    independent of total knowledge base size (strictly O(1) per query). -/
theorem encyclopedicRetrievalBoundedO1
    (queries : List QueryBudget11)
    (hBound : ∀ q ∈ queries,
      q.queryTerms ≤ MAX_QUERY_TERMS ∧
      q.maxPostings ≤ MAX_POSTINGS ∧
      q.planClauses ≤ MAX_CLAUSES) :
    (queries.map queryWork11).sum ≤ queries.length * MAX_WORK_PER_QUERY_11 := by
  induction queries with
  | nil => simp
  | cons q rest ih =>
    have hq := hBound q (by simp)
    have hrest := ih (fun r hr => hBound r (List.mem_cons_of_mem q hr))
    have hPost : 1 + q.maxPostings ≤ 1 + MAX_POSTINGS := Nat.add_le_add_left hq.2.1 1
    have hRet : q.queryTerms * (1 + q.maxPostings) ≤ MAX_QUERY_TERMS * (1 + MAX_POSTINGS) :=
      Nat.mul_le_mul hq.1 hPost
    have hPlan : q.planClauses * 8 ≤ MAX_CLAUSES * 8 :=
      Nat.mul_le_mul_right 8 hq.2.2
    have hOne : queryWork11 q ≤ MAX_WORK_PER_QUERY_11 :=
      Nat.add_le_add hRet hPlan
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul,
      Nat.add_comm (rest.length * MAX_WORK_PER_QUERY_11) MAX_WORK_PER_QUERY_11]
    exact Nat.add_le_add hOne hrest

#print axioms lowEvidenceForcesAbstain
#print axioms copyRealizerZeroFabrication
#print axioms controllerZeroFabrication
#print axioms planLengthBounded
#print axioms creativeOutsideKbDeclined
#print axioms encyclopedicRetrievalBoundedO1

end Alana11
