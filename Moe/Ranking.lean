import Std

/-!
# Routing with a deterministic tie policy

A score is an unbounded integer. Only IDs below `n` are observed.
A larger score wins. For equal scores the smaller expert ID wins.
We separate the question of membership (`Perm`) from slot order (`=`).
-/

namespace Moe

abbrev Score := Nat → Int

def Before (a : Int) (i : Nat) (b : Int) (j : Nat) : Prop :=
  b < a ∨ (a = b ∧ i ≤ j)

instance (a : Int) (i : Nat) (b : Int) (j : Nat) : Decidable (Before a i b j) := by
  unfold Before
  infer_instance

abbrev Prior (s : Score) (i j : Nat) : Prop := Before (s i) i (s j) j

/-- The reference algorithm uses structural recursion, so saved instances
can be replayed by the kernel without a native oracle. -/
def insert (s : Score) (i : Nat) : List Nat → List Nat
  | [] => [i]
  | j :: js => if Prior s i j then i :: j :: js else j :: insert s i js

theorem insert_perm (s : Score) (i : Nat) (ids : List Nat) :
    (insert s i ids).Perm (i :: ids) := by
  induction ids with
  | nil => exact List.Perm.refl _
  | cons j js ih =>
    rw [insert]
    split
    · exact List.Perm.refl _
    · exact (ih.cons j).trans (List.Perm.swap _ _ _)

theorem insert_sorted (s : Score) (i : Nat) {ids : List Nat}
    (h : ids.Pairwise (Prior s)) : (insert s i ids).Pairwise (Prior s) := by
  induction ids with
  | nil => exact List.pairwise_singleton _ _
  | cons j js ih =>
    rw [insert]
    have hjs := List.pairwise_cons.mp h
    split
    next hi =>
      refine List.pairwise_cons.mpr ⟨?_, h⟩
      intro a ha
      rcases List.mem_cons.mp ha with rfl | hmem
      · exact hi
      · have hj := hjs.1 _ hmem
        unfold Prior Before at *
        omega
    next hn =>
      refine List.pairwise_cons.mpr ⟨?_, ih hjs.2⟩
      intro a ha
      rcases List.mem_cons.mp ((insert_perm s i js).mem_iff.mp ha) with rfl | hmem
      · unfold Prior Before at *
        omega
      · exact hjs.1 a hmem

def arrange (s : Score) (ids : List Nat) : List Nat :=
  ids.foldr (insert s) []

theorem arrange_sorted (s : Score) (ids : List Nat) :
    (arrange s ids).Pairwise (Prior s) := by
  induction ids with
  | nil => exact List.Pairwise.nil
  | cons i _ ih => exact insert_sorted s i ih

theorem arrange_perm (s : Score) (ids : List Nat) : (arrange s ids).Perm ids := by
  induction ids with
  | nil => exact List.Perm.nil
  | cons i _ ih => exact (insert_perm s i _).trans (ih.cons i)

def fast (s : Score) (ids : List Nat) : List Nat :=
  ids.mergeSort (fun i j => decide (Prior s i j))

/-- The CLI may use the standard-library merge sort. This proof connects
its native sorting path to the small kernel-reducible reference. -/
@[csimp] theorem arrange_eq_fast : @arrange = @fast := by
  funext s ids
  have hs : (fast s ids).Pairwise (Prior s) := by
    apply List.Pairwise.imp (R := fun i j => decide (Prior s i j) = true)
    · exact fun h => of_decide_eq_true h
    · apply List.pairwise_mergeSort
      · intro a b c
        simp only [decide_eq_true_eq, Prior, Before]
        omega
      · intro a b
        simp only [Bool.or_eq_true, decide_eq_true_eq, Prior, Before]
        omega
  apply List.Perm.eq_of_pairwise _ (arrange_sorted s ids) hs
  · exact (arrange_perm s ids).trans (List.mergeSort_perm _ _).symm
  · intro a b _ _ h₁ h₂
    unfold Prior Before at h₁ h₂
    omega

def rank (n : Nat) (s : Score) : List Nat := arrange s (List.range n)

def top (n k : Nat) (s : Score) : List Nat := (rank n s).take k

def rest (n k : Nat) (s : Score) : List Nat := (rank n s).drop k

variable {n k : Nat} {s t : Score}

theorem cut (n k : Nat) (s : Score) : top n k s ++ rest n k s = rank n s :=
  List.take_append_drop _ _

theorem rank_nodup (n : Nat) (s : Score) : (rank n s).Nodup :=
  (arrange_perm s _).nodup_iff.mpr List.nodup_range

theorem cut_nodup (n k : Nat) (s : Score) : (top n k s ++ rest n k s).Nodup :=
  (cut n k s).symm ▸ rank_nodup n s

theorem top_nodup (n k : Nat) (s : Score) : (top n k s).Nodup :=
  (List.nodup_append.mp (cut_nodup n k s)).1

theorem top_length (n k : Nat) (s : Score) : (top n k s).length = min k n := by
  simp [top, rank, (arrange_perm s (List.range n)).length_eq]

theorem rank_bound {i : Nat} : i ∈ rank n s ↔ i < n := by
  rw [rank, (arrange_perm _ _).mem_iff, List.mem_range]

theorem top_bound {i : Nat} (h : i ∈ top n k s) : i < n := by
  apply (rank_bound (s := s)).mp
  rw [← cut n k s]
  exact List.mem_append_left _ h

theorem rest_spec {i : Nat} : i ∈ rest n k s ↔ i < n ∧ i ∉ top n k s := by
  have all : i ∈ top n k s ∨ i ∈ rest n k s ↔ i < n := by
    rw [← List.mem_append, cut, rank_bound]
  constructor
  · intro hi
    exact ⟨all.mp (.inr hi), fun ht =>
      (List.nodup_append.mp (cut_nodup n k s)).2.2 _ ht _ hi rfl⟩
  · rintro ⟨h, hn⟩
    exact (all.mpr h).resolve_left hn

theorem top_sorted (n k : Nat) (s : Score) : (top n k s).Pairwise (Prior s) :=
  (arrange_sorted s (List.range n)).take

theorem frontier {i j : Nat} (hi : i ∈ top n k s) (hj : j ∈ rest n k s) :
    Prior s i j :=
  (arrange_sorted s (List.range n)).rel_of_mem_take_of_mem_drop hi hj

/-- When rescoring, the selected experts can change order. Their *set* is
unchanged exactly if they still precede every excluded expert. -/
theorem perm_iff (hk : k ≤ n) :
    (top n k s).Perm (top n k t) ↔
      ∀ i ∈ top n k s, ∀ j ∈ rest n k s, Prior t i j := by
  constructor
  · intro hp i hi j hj
    exact frontier (hp.mem_iff.mp hi) (rest_spec.mpr
      ⟨(rest_spec.mp hj).1, fun h => (rest_spec.mp hj).2 (hp.mem_iff.mpr h)⟩)
  · intro h
    let left := arrange t (top n k s)
    let right := arrange t (rest n k s)
    have hp : (left ++ right).Perm (rank n t) := by
      have step := (arrange_perm t (top n k s)).append (arrange_perm t (rest n k s))
      rw [cut] at step
      exact step.trans ((arrange_perm s (List.range n)).trans (arrange_perm t _).symm)
    have hs : (left ++ right).Pairwise (Prior t) := by
      refine List.pairwise_append.mpr ⟨arrange_sorted _ _, arrange_sorted _ _, ?_⟩
      exact fun i hi j hj => h i ((arrange_perm _ _).mem_iff.mp hi)
        j ((arrange_perm _ _).mem_iff.mp hj)
    have he : left ++ right = rank n t := hp.eq_of_pairwise (by
      intro a b _ _ h₁ h₂
      unfold Prior Before at h₁ h₂
      omega) hs (arrange_sorted t _)
    have hl : left.length = k := by
      rw [show left.length = (top n k s).length from (arrange_perm _ _).length_eq,
        top_length, Nat.min_eq_left hk]
    have he' : top n k t = left := by
      unfold top
      rw [← he, ← hl, List.take_left]
    rw [he']
    exact (arrange_perm t _).symm

end Moe
