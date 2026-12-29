import Moe.Ranking

/-!
# Exact top-k stability radius

A single perturbation can simultaneously depress the selected scores and
raise the rest. Both parts keep their internal order, so a boundary test
gives a necessary as well as sufficient condition. Equalities use IDs.
-/

namespace Moe

/-- Independent integer errors at each in-range expert. -/
def Within (n ε : Nat) (s t : Score) : Prop :=
  ∀ i, i < n → s i - ε ≤ t i ∧ t i ≤ s i + ε

def Robust (n k ε : Nat) (s : Score) : Prop :=
  ∀ t, Within n ε s t → (top n k s).Perm (top n k t)

/-- An executable adverse perturbation with no search. -/
def adverse (n k ε : Nat) (s : Score) : Score := fun i =>
  if i ∈ top n k s then s i - ε else s i + ε

theorem adverse_within (n k ε : Nat) (s : Score) :
    Within n ε s (adverse n k ε s) := by
  intro i _
  unfold adverse
  split <;> omega

variable {n k ε : Nat} {s : Score}

theorem robust_iff_adverse (hk : k ≤ n) :
    Robust n k ε s ↔ (top n k s).Perm (top n k (adverse n k ε s)) := by
  constructor
  · exact fun h => h _ (adverse_within _ _ _ _)
  · intro h t ht
    apply (perm_iff hk).mpr
    intro i hi j hj
    have hx := (perm_iff hk).mp h i hi j hj
    have low := ht i (top_bound hi)
    have high := ht j (rest_spec.mp hj).1
    simp only [Prior, Before, adverse, ite_eq_left hi, ite_eq_right (rest_spec.mp hj).2] at hx
    unfold Prior Before
    omega

structure Cut where
  selected : Nat
  excluded : Nat
  deriving Repr, DecidableEq

def boundary (n k : Nat) (s : Score) : Option Cut := do
  let i ← (top n k s).getLast?
  let j ← (rest n k s).head?
  return ⟨i, j⟩

/-- First integer error budget at which the boundary can flip.
    When the selected ID wins ties, equality at twice the budget is safe. -/
def Cut.firstBreak (c : Cut) (s : Score) : Nat :=
  let gap := (s c.selected - s c.excluded).toNat
  if c.selected ≤ c.excluded then gap / 2 + 1 else (gap + 1) / 2

theorem firstBreak_iff {i j : Nat} (h : Prior s i j) :
    ε < (Cut.mk i j).firstBreak s ↔ Before (s i - ε) i (s j + ε) j := by
  unfold Prior Before at h
  simp only [Cut.firstBreak, Before]
  split <;> omega

/-- A missing boundary means every admissible perturbation keeps the set. -/
def stable (n k ε : Nat) (s : Score) : Bool :=
  match boundary n k s with
  | none => true
  | some c => decide (ε < c.firstBreak s)

private theorem last_le {xs : List Nat} {i a : Nat}
    (hs : xs.Pairwise (Prior s)) (hi : xs.getLast? = some i) (ha : a ∈ xs) :
    Prior s a i := by
  obtain ⟨ys, rfl⟩ := List.getLast?_eq_some_iff.mp hi
  rcases List.mem_append.mp ha with hin | hin
  · exact (List.pairwise_append.mp hs).2.2 a hin i (by simp)
  · have : a = i := by simpa using hin
    simp [Prior, Before, this]

private theorem head_ge {xs : List Nat} {j b : Nat}
    (hs : xs.Pairwise (Prior s)) (hj : xs.head? = some j) (hb : b ∈ xs) :
    Prior s j b := by
  obtain ⟨ys, rfl⟩ := List.head?_eq_some_iff.mp hj
  rcases List.mem_cons.mp hb with he | hin
  · simp [Prior, Before, he]
  · exact (List.pairwise_cons.mp hs).1 b hin

/-- A Boolean check of two IDs decides the universal perturbation property. -/
theorem stable_iff (hk : k ≤ n) :
    stable n k ε s = true ↔ Robust n k ε s := by
  rw [robust_iff_adverse hk, perm_iff hk]
  unfold stable boundary
  cases hl : (top n k s).getLast? with
  | none =>
    have he := List.getLast?_eq_none_iff.mp hl
    simp [he]
  | some i =>
    cases hr : (rest n k s).head? with
    | none =>
      have he := List.head?_eq_none_iff.mp hr
      simp [he]
    | some j =>
      have hi : i ∈ top n k s := by
        obtain ⟨ys, hy⟩ := List.getLast?_eq_some_iff.mp hl
        simp [hy]
      have hj : j ∈ rest n k s := by
        obtain ⟨ys, hy⟩ := List.head?_eq_some_iff.mp hr
        simp [hy]
      change decide (ε < (Cut.mk i j).firstBreak s) = true ↔ _
      rw [decide_eq_true_eq, firstBreak_iff (frontier hi hj)]
      constructor
      · intro h a ha b hb
        have h₁ := last_le (top_sorted _ _ _) hl ha
        have h₂ := head_ge (s := s) (arrange_sorted _ _).drop hr hb
        simp only [Prior, Before, adverse, ite_eq_left ha, ite_eq_right (rest_spec.mp hb).2]
        unfold Prior Before at h₁ h₂
        unfold Before at h
        omega
      · intro h
        simpa only [Prior, adverse, ite_eq_left hi, ite_eq_right (rest_spec.mp hj).2] using h i hi j hj

theorem unstable_witness (hk : k ≤ n) (bad : stable n k ε s = false) :
    Within n ε s (adverse n k ε s) ∧ ¬(top n k s).Perm (top n k (adverse n k ε s)) :=
  ⟨adverse_within _ _ _ _, fun h => by
    have h' := (stable_iff hk).mpr ((robust_iff_adverse hk).mpr h)
    simp [bad] at h'⟩

end Moe
