import Moe.Dispatch

/-!
# Capacity is exact

Even a dispatcher that can choose arbitrary hole positions and reorder
each expert's local work cannot beat the maximum load. No live slot may be
silently dropped when a worker is full.
-/

namespace Moe

abbrev Matrix := List (List Int)

def lookup (xs : List Int) : Score := fun i => xs[i]?.getD 0

def route (n k : Nat) (s : Matrix) : Selection :=
  s.map fun row => top n k (lookup row)

theorem route_in_range (n k : Nat) (s : Matrix) : InRange n (jobs (route n k s)) := by
  intro j h
  obtain ⟨row, hr, he⟩ := jobs_spec.mp h
  obtain ⟨scores, _, rfl⟩ := List.mem_map.mp (List.mem_of_getElem? hr)
  exact top_bound (List.mem_of_getElem? he)

theorem route_size (n k : Nat) (s : Matrix) :
    (jobs (route n k s)).length = s.length * min k n := by
  have sum_const (a m : Nat) : (List.replicate a m).sum = a * m := by
    induction a with
    | zero => simp
    | succ a ih => simp [List.replicate_succ, ih, Nat.succ_mul, Nat.add_comm]
  have hz := List.zipIdx_map_fst 0 (route n k s)
  have hl : ((route n k s).zipIdx.map fun a => a.1.length) =
      (route n k s).map List.length := by
    simpa only [List.map_map, Function.comp_def] using congrArg (List.map List.length) hz
  simp only [jobs, List.length_flatMap, emit, List.length_map, List.length_zipIdx, hl]
  simp [route, List.map_map, Function.comp_def, top_length, List.map_const', sum_const]

theorem unpad_expert {row : List (Option Origin)} {e : Nat} {j : Job}
    (h : j ∈ unpad e row) : j.1 = e := by
  obtain ⟨o, _, ho⟩ := List.mem_filterMap.mp h
  cases o <;> simp_all; grind

private theorem skip_rows (e : Nat) (rows : List (List (Option Origin) × Nat))
    (apart : ∀ r ∈ rows, r.2 ≠ e) :
    bucket (rows.flatMap (fun p => unpad p.2 p.1)) e = [] := by
  apply List.filter_eq_nil_iff.mpr
  intro j hj
  obtain ⟨r, hr, hp⟩ := List.mem_flatMap.mp hj
  simp [unpad_expert hp, apart r hr]

private theorem row_bound (e cap : Nat) (rows : List (List (Option Origin) × Nat))
    (ordered : rows.Pairwise (fun a b => a.2 < b.2))
    (sizes : ∀ r ∈ rows, r.1.length = cap) :
    (bucket (rows.flatMap (fun p => unpad p.2 p.1)) e).length ≤ cap := by
  induction rows with
  | nil => simp [bucket]
  | cons r rows ih =>
    have ord := List.pairwise_cons.mp ordered
    have short : (unpad r.2 r.1).length ≤ cap :=
      Nat.le_trans (List.length_filterMap_le _ _) (Nat.le_of_eq (sizes r (by simp)))
    rw [List.flatMap_cons, bucket, List.filter_append]
    by_cases he : r.2 = e
    · have tail := skip_rows e rows (fun q hq => Nat.ne_of_gt (he ▸ ord.1 q hq))
      unfold bucket at tail
      rw [tail, List.append_nil]
      exact Nat.le_trans (List.length_filter_le _ _) short
    · have empty : (unpad r.2 r.1).filter (fun j => j.1 == e) = [] :=
        List.filter_eq_nil_iff.mpr fun j hj => by simp [unpad_expert hj, he]
      rw [empty, List.nil_append]
      exact ih ord.2 (fun a ha => sizes a (by simp [ha]))

theorem check_fits {g : Grid} {n cap : Nat} {ys : Selection}
    (v : check n cap ys g = true) : Fits n cap (jobs ys) := by
  obtain ⟨shape, perm⟩ := check_iff.mp v
  simp only [rectangular, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at shape
  intro e _
  rw [bucket, ← (perm.filter _).length_eq]
  apply row_bound _ _ _ (indices_sorted g)
  exact fun a ha => shape.2 _ (List.fst_mem_of_mem_zipIdx ha)

def loads (n : Nat) (xs : List Job) : List Nat :=
  (List.range n).map fun e => (bucket xs e).length

def required (n : Nat) (xs : List Job) : Nat := (loads n xs).foldl max 0

theorem peak (xs : List Nat) (cap offset : Nat) :
    xs.foldl max offset ≤ cap ↔ offset ≤ cap ∧ ∀ x ∈ xs, x ≤ cap := by
  induction xs generalizing offset with
  | nil => simp
  | cons a xs ih =>
    simp only [List.foldl_cons, ih, List.forall_mem_cons]
    constructor
    · exact fun ⟨hm, ht⟩ => ⟨by omega, by omega, ht⟩
    · exact fun ⟨ho, ha, ht⟩ => ⟨by omega, ht⟩

theorem required_iff (n cap : Nat) (xs : List Job) :
    required n xs ≤ cap ↔ Fits n cap xs := by
  simp [required, peak, loads, Fits]

/-- Exact minimum expert capacity over *all* lossless layouts. -/
theorem feasible (n k cap : Nat) (s : Matrix) :
    (∃ g, check n cap (route n k s) g = true) ↔ required n (jobs (route n k s)) ≤ cap := by
  rw [required_iff]
  exact ⟨fun ⟨_, h⟩ => check_fits h, fun h =>
    ⟨_, (canonical_iff (route_in_range n k s)).mpr h⟩⟩

end Moe
