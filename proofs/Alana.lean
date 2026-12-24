/- ALANA 0.1. An observation is one training group supporting a polarity.
   A circuit is a tree (shared subcircuits may be duplicated), with arbitrary
   pure binary gates. Three-valued decisions can use two Boolean wires. -/
namespace Alana

inductive Support where
  | empty
  | one (id : Nat)
  | many
  deriving DecidableEq, Repr

open Support

def includeId (s : Support) (id : Nat) : Support :=
  match s with
  | empty => one id
  | one k => if k = id then one k else many
  | many => many

def live (s : Support) (drop : Option Nat) : Bool :=
  match s with
  | empty => false
  | one k => decide (drop ≠ some k)
  | many => true

theorem online (s : Support) (g : Nat) (d : Option Nat) :
    live (includeId s g) d = (live s d || decide (d ≠ some g)) := by
  cases s with
  | empty => simp [includeId, live]
  | many => simp [includeId, live]
  | one k =>
    by_cases eq : k = g
    · subst g; simp [includeId, live]
    · by_cases h : d = some k
      · subst d; simp [includeId, live, eq]
      · simp [includeId, live, eq, h]

def compress (xs : List Nat) : Support := xs.foldl includeId empty

def ref (xs : List Nat) (d : Option Nat) : Bool :=
  xs.any fun i => decide (d ≠ some i)

theorem exactFold (xs : List Nat) (d : Option Nat) (s : Support) :
    live (xs.foldl includeId s) d = (live s d || ref xs d) := by
  induction xs generalizing s with
  | nil => simp [ref]
  | cons x xs ih => simp [ih, online, ref, Bool.or_assoc]

theorem exactCell (xs : List Nat) (d : Option Nat) :
    live (compress xs) d = ref xs d := by
  rw [compress, exactFold]
  simp [live]

-- Distinct support states can always be told apart by an allowed observation.
theorem distinguish {s t : Support} (h : ∀ d, live s d = live t d) : s = t := by
  have z := h none
  cases s <;> cases t <;> simp [live] at z ⊢
  · rename_i a b
    have hb := h (some a)
    simpa [live] using hb
  · rename_i a
    have ha := h (some a)
    simp [live] at ha
  · rename_i b
    have hb := h (some b)
    simp [live] at hb

structure Pulse where
  base : Bool
  ids : List Nat
  alt : Nat → Bool

def read (p : Pulse) (d : Option Nat) : Bool :=
  match d with
  | none => p.base
  | some k => if k ∈ p.ids then p.alt k else p.base

def fire (s : Support) : Pulse :=
  ⟨live s none, match s with | one k => [k] | _ => [], fun i => live s (some i)⟩

theorem exactFire (s : Support) (d : Option Nat) :
    read (fire s) d = live s d := by
  cases d with
  | none => rfl
  | some k =>
    cases s with
    | one i =>
      by_cases e : k = i <;> simp [fire, read, live, e]
    | _ => simp [fire, read, live]

def gate (f : Bool → Bool → Bool) (a b : Pulse) : Pulse :=
  let base := f a.base b.base
  let alt := fun i => f (read a (some i)) (read b (some i))
  ⟨base, (a.ids ++ b.ids).filter (fun i => alt i != base), alt⟩

theorem exactGate (f : Bool → Bool → Bool) (a b : Pulse) (d : Option Nat) :
    read (gate f a b) d = f (read a d) (read b d) := by
  cases d with
  | none => rfl
  | some i =>
    by_cases e : f (read a (some i)) (read b (some i)) = f a.base b.base
    · simp only [read, gate, List.mem_filter] at e ⊢
      simp [e]
    · have mem : i ∈ a.ids ++ b.ids := by
        by_cases ha : i ∈ a.ids
        · exact List.mem_append.mpr (.inl ha)
        by_cases hb : i ∈ b.ids
        · exact List.mem_append.mpr (.inr hb)
        exact False.elim (e (by simp [read, ha, hb]))
      have h : i ∈ (gate f a b).ids := List.mem_filter.mpr ⟨mem, by simp [e]⟩
      rw [read, ite_eq_left h]
      rfl

inductive Net where
  | leaf (xs : List Nat)
  | join (f : Bool → Bool → Bool) (a b : Net)

def run : Net → Pulse
  | .leaf xs => fire (compress xs)
  | .join f a b => gate f (run a) (run b)

def rebuild (d : Option Nat) : Net → Bool
  | .leaf xs => ref xs d
  | .join f a b => f (rebuild d a) (rebuild d b)

theorem exactNet (n : Net) (d : Option Nat) :
    read (run n) d = rebuild d n := by
  induction n with
  | leaf xs => simp [run, rebuild, exactFire, exactCell]
  | join f a b ha hb => simp [run, rebuild, exactGate, ha, hb]

theorem stable (n : Net) (h : (run n).ids = []) (d : Option Nat) :
    rebuild d n = rebuild none n := by
  rw [← exactNet, ← exactNet]
  cases d <;> simp [read, h]

def leaves : Net → Nat
  | .leaf _ => 1
  | .join _ a b => leaves a + leaves b

theorem bounded (n : Net) : (run n).ids.length ≤ leaves n := by
  induction n with
  | leaf xs =>
    simp only [run, leaves]
    cases compress xs <;> simp [fire]
  | join f a b ha hb =>
    simp only [run, gate, leaves]
    apply Nat.le_trans (List.length_filter_le _ _)
    rw [List.length_append]
    exact Nat.add_le_add ha hb

-- The same counterfactual must be used on reconvergent branches.
example : (run (.join (· == ·) (.leaf [8]) (.leaf [8]))).ids = [] := by decide

-- Stability is compatible with a wrong answer when ground truth is false.
example : (run (.leaf [1,2])).ids = [] ∧ rebuild none (.leaf [1,2]) ≠ false := by decide

#print axioms exactCell
#print axioms distinguish
#print axioms exactGate
#print axioms exactNet
#print axioms stable
#print axioms bounded
end Alana
