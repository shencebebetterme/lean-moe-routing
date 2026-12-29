import Moe.Combine

/-!
# A tight capacity certificate under independent integer perturbations

For a fixed expert, adding ε to its score and subtracting ε from each
competitor's score is optimal *for every token*. This constructs one batch
attaining that expert's worst load. Different experts can have different
witnesses. Their coordinatewise maximum is the exact necessary and sufficient
capacity for one common row width, even if routing decisions can flip.
-/

namespace Moe

variable {s t : Score} {n k e ε : Nat}

def earlier (s : Score) (e j : Nat) : Bool := decide (j ≠ e ∧ Prior s j e)

/-- Membership does not require re-running the sort for every hypothetical row. -/
theorem mem_iff_rank (hk : k ≤ n) (he : e < n) :
    e ∈ top n k s ↔ (List.range n).countP (earlier s e) < k := by
  rw [← (arrange_perm s (List.range n)).countP_eq]
  change e ∈ top n k s ↔ (rank n s).countP _ < k
  rw [← cut n k s, List.countP_eq_length_filter, List.filter_append, List.length_append]
  have len : (top n k s).length = k := by rw [top_length, Nat.min_eq_left hk]
  constructor
  · intro h
    have short : ((top n k s).filter (earlier s e)).length < (top n k s).length :=
      List.length_filter_lt_length_iff_exists.mpr ⟨e, h, by simp [earlier]⟩
    have empty : (rest n k s).filter (earlier s e) = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro j hj
      have rel := frontier h hj
      intro hbad
      have rev := of_decide_eq_true hbad
      unfold Prior Before at rel rev
      omega
    rw [empty, List.length_nil]
    omega
  · intro h
    apply Classical.byContradiction
    intro hn
    have hall : (top n k s).filter (earlier s e) = top n k s := by
      apply List.filter_eq_self.mpr
      intro j hj
      exact decide_eq_true ⟨fun eq => hn (eq ▸ hj), frontier hj (rest_spec.mpr ⟨he, hn⟩)⟩
    rw [hall] at h
    omega

def boost (ε e : Nat) (s : Score) : Score := fun j =>
  if j = e then s j + ε else s j - ε

def favor (n ε e : Nat) (xs : List Int) : List Int :=
  (List.range n).map (boost ε e (lookup xs))

theorem lookup_favor {j : Nat} (hj : j < n) (xs : List Int) :
    lookup (favor n ε e xs) j = boost ε e (lookup xs) j := by
  simp [lookup, favor, List.getElem?_range hj]

theorem favor_within (n ε e : Nat) (xs : List Int) :
    Within n ε (lookup xs) (lookup (favor n ε e xs)) := by
  intro j hj
  rw [lookup_favor hj]
  unfold boost
  split <;> omega

private theorem count_mono {p q : Nat → Bool} {xs : List Nat}
    (h : ∀ i ∈ xs, p i = true → q i = true) : xs.countP p ≤ xs.countP q := by
  induction xs with
  | nil => simp
  | cons i xs ih =>
    rw [List.countP_cons, List.countP_cons]
    have h₁ := h i (by simp)
    have h₂ := ih (fun j hj => h j (by simp [hj]))
    split <;> split <;> first | omega | contradiction | grind

theorem favor_max {xs : List Int} (hk : k ≤ n) (he : e < n)
    (bound : Within n ε (lookup xs) t) (chosen : e ∈ top n k t) :
    e ∈ top n k (lookup (favor n ε e xs)) := by
  apply (mem_iff_rank hk he).mpr
  refine Nat.lt_of_le_of_lt (count_mono ?_) ((mem_iff_rank hk he).mp chosen)
  intro j hj
  have hj' := List.mem_range.mp hj
  have lo := (bound j hj').1
  have hi := (bound e he).2
  simp only [earlier, decide_eq_true_eq, Prior, Before, lookup_favor hj', lookup_favor he,
    boost, ite_true]
  intro h
  apply decide_eq_true
  split at h <;> omega

/-- Independent score perturbations, with a full row of exactly n observed
scores per token. -/
def Nearby (n ε : Nat) : Matrix → Matrix → Prop
  | [], [] => True
  | x :: xs, y :: ys => y.length = n ∧ Within n ε (lookup x) (lookup y) ∧ Nearby n ε xs ys
  | _, _ => False

def stress (n ε e : Nat) (xs : Matrix) : Matrix := xs.map (favor n ε e)

theorem stress_nearby (n ε e : Nat) (xs : Matrix) : Nearby n ε xs (stress n ε e xs) := by
  induction xs with
  | nil => trivial
  | cons x xs ih => exact ⟨by simp [favor], favor_within n ε e x, ih⟩

private theorem count_nodup (xs : List Nat) (e : Nat) (h : xs.Nodup) :
    xs.count e = if e ∈ xs then 1 else 0 := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    obtain ⟨hne, nodup⟩ := List.nodup_cons.mp h
    by_cases he : a = e
    · subst a; simp [List.count_eq_zero_of_not_mem hne]
    · simp [ih nodup, he, Ne.symm he]

theorem job_count (ys : Selection) (e : Nat) :
    (bucket (jobs ys) e).length = ys.flatten.count e := by
  have he : (jobs ys).map Prod.fst = ys.flatten := by
    rw [jobs, List.map_flatMap]
    simp only [emit_experts, List.flatMap_def, List.zipIdx_map_fst]
  rw [← he, List.count_eq_length_filter, List.filter_map, List.length_map]
  rfl

theorem demand (s : Matrix) (n k e : Nat) :
    (bucket (jobs (route n k s)) e).length =
      s.countP (fun x => decide (e ∈ top n k (lookup x))) := by
  rw [job_count]
  induction s with
  | nil => rfl
  | cons x xs ih =>
    simp only [route, List.map_cons, List.flatten_cons, List.count_append, List.countP_cons,
      count_nodup _ e (top_nodup _ _ _), decide_eq_true_eq]
    unfold route at ih
    rw [ih, Nat.add_comm]

def canReach (n k ε e : Nat) (x : List Int) : Bool :=
  decide ((List.range n).countP (earlier (lookup (favor n ε e x)) e) < k)

def peakLoad (n k ε : Nat) (xs : Matrix) (e : Nat) : Nat :=
  xs.countP (canReach n k ε e)

theorem peak_load_le {xs ys : Matrix} (hk : k ≤ n) (he : e < n) (h : Nearby n ε xs ys) :
    (bucket (jobs (route n k ys)) e).length ≤ peakLoad n k ε xs e := by
  rw [demand]
  unfold peakLoad
  induction xs generalizing ys with
  | nil => cases ys <;> simp_all [Nearby]
  | cons x xs ih =>
    cases ys with
    | nil => simp [Nearby] at h
    | cons y ys =>
      have step := ih h.2.2
      rw [List.countP_cons, List.countP_cons]
      have hm : e ∈ top n k (lookup y) → canReach n k ε e x = true := fun hy =>
        decide_eq_true ((mem_iff_rank hk he).mp (favor_max hk he h.2.1 hy))
      simp only [decide_eq_true_eq]
      split <;> split <;> first | omega | grind

theorem peak_load_attained (xs : Matrix) (hk : k ≤ n) (he : e < n) :
    (bucket (jobs (route n k (stress n ε e xs))) e).length = peakLoad n k ε xs e := by
  rw [demand]
  simp only [stress, List.countP_map, peakLoad]
  apply List.countP_congr
  intro x _
  simp only [Function.comp_def, decide_eq_true_eq, canReach, mem_iff_rank hk he]

def worstLoads (n k ε : Nat) (xs : Matrix) : List Nat :=
  (List.range n).map (peakLoad n k ε xs)

def robustCapacity (n k ε : Nat) (xs : Matrix) : Nat :=
  (worstLoads n k ε xs).foldl max 0

/-- Quantifier order matters. The grid may adapt to the perturbed batch,
but its row width must work for *all* nearby batches. -/
theorem robust_capacity_iff (xs : Matrix) (hk : k ≤ n) (ε cap : Nat) :
    robustCapacity n k ε xs ≤ cap ↔
      ∀ ys, Nearby n ε xs ys → ∃ g, check n cap (route n k ys) g = true := by
  simp only [robustCapacity, worstLoads, peak, Nat.zero_le, true_and,
    List.forall_mem_map, List.mem_range, feasible, required_iff, Fits]
  constructor
  · intro h ys hy e he
    exact Nat.le_trans (peak_load_le hk he hy) (h e he)
  · intro h e he
    rw [← peak_load_attained xs hk he]
    exact h _ (stress_nearby n ε e xs) e he

end Moe
