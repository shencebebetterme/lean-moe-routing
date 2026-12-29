import Moe.RobustCapacity

/-!
# Observable trace contract

The physical table is a candidate dispatch. Packed worker responses and
the final token outputs, when present, are compared with independent dense
tables. The reference tables are inputs, not evidence of network execution.
-/

namespace Moe

abbrev Observed := List (List (Option Int))

structure Data where
  gates : Matrix
  responses : Matrix
  observed : Option Observed := none
  claimed : Option (List Int) := none
  deriving Repr

def Data.cost (d : Data) : Value := weighted d.gates d.responses

/-- Preserve padding and read responses by the token and physical expert,
independently of slot order within the expert row. -/
def readings (responses : Matrix) (g : Grid) : Observed :=
  g.zipIdx.map fun r => r.1.map fun o =>
    o.map fun key => lookup (responses[key.1]?.getD []) r.2

theorem readings_cell {g : Grid} {e offset : Nat} {row : List (Option Origin)}
    {key : Origin} (h₁ : g[e]? = some row) (h₂ : row[offset]? = some (some key))
    (responses : Matrix) :
    ((readings responses g)[e]?.bind fun r => r[offset]?) =
      some (some (lookup (responses[key.1]?.getD []) e)) := by
  simp [readings, List.getElem?_zipIdx, h₁, h₂]

def matches? [DecidableEq α] (arg : Option α) (expected : α) : Bool :=
  match arg with
  | none => true
  | some value => decide (value = expected)

theorem matches_iff [DecidableEq α] {arg : Option α} {expected : α} :
    matches? arg expected = true ↔ ∀ supplied, arg = some supplied → supplied = expected := by
  cases arg <;> simp [matches?]

def verify (n cap : Nat) (ys : Selection) (g : Grid) (d : Data) : Bool :=
  check n cap ys g &&
    matches? d.observed (readings d.responses g) &&
    matches? d.claimed (combine d.cost g ys.length)

/-- Equivalent to the *dense* trace contract, which does not run a scatter
or use the physical order to define the expected output. -/
theorem verify_iff {n cap : Nat} {ys : Selection} {g : Grid} {d : Data} :
    verify n cap ys g d = true ↔
      check n cap ys g = true ∧
      (∀ v, d.observed = some v → v = readings d.responses g) ∧
      (∀ c, d.claimed = some c → c = reference d.cost ys) := by
  simp only [verify, Bool.and_eq_true, matches_iff]
  constructor
  · rintro ⟨⟨grid, vals⟩, out⟩
    rw [combine_eq grid] at out
    exact ⟨grid, vals, out⟩
  · rintro ⟨grid, vals, out⟩
    rw [combine_eq grid]
    exact ⟨⟨grid, vals⟩, out⟩

/-- A verdict on the current trace. A positive verdict does not imply
robustness to score perturbations, which is checked separately. -/
def accept (n k cap : Nat) (scores : Matrix) (g : Grid) (values : Option Data) : Bool :=
  match values with
  | none => check n cap (route n k scores) g
  | some d => verify n cap (route n k scores) g d

theorem accept_grid {n k cap : Nat} {scores : Matrix} {g : Grid} {values : Option Data}
    (h : accept n k cap scores g values = true) :
    check n cap (route n k scores) g = true := by
  cases values with
  | none => exact h
  | some d => exact (verify_iff.mp h).1

theorem accept_exact {n k cap : Nat} {scores : Matrix} {g : Grid} {d : Data}
    {expected : List Int} (h : accept n k cap scores g (some d) = true)
    (claimed : d.claimed = some expected) :
    expected = reference d.cost (route n k scores) :=
  (verify_iff.mp h).2.2 expected claimed

def flags (n k ε : Nat) (scores : Matrix) : List Bool :=
  scores.map fun row => stable n k ε (lookup row)

theorem flags_iff {n k ε : Nat} {scores : Matrix} (hk : k ≤ n) :
    (flags n k ε scores).all id = true ↔ ∀ row ∈ scores, Robust n k ε (lookup row) := by
  simp [flags, List.all_eq_true, stable_iff hk]

end Moe
