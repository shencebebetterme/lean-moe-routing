import Moe.Ranking

/-!
# A lossless expert-major dispatch plan

Every row in `Selection` lists expert IDs in rank order. The source of a
live slot is the pair (token ID, rank), never just a token ID. Expert IDs
are *implicit* in a grid, recovered from the physical row on decoding.
Padding is absent data, not a sentinel expert or a fake token.
-/

namespace Moe

abbrev Origin := Nat × Nat
abbrev Job := Nat × Origin
abbrev Selection := List (List Nat)
abbrev Grid := List (List (Option Origin))

def emit (token : Nat) (ids : List Nat) : List Job :=
  ids.zipIdx.map fun p => (p.1, token, p.2)

def jobs (ys : Selection) : List Job :=
  ys.zipIdx.flatMap fun p => emit p.2 p.1

def LexEarlier (a b : Origin) : Prop :=
  a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2)

def Ordered (xs : List Job) : Prop := xs.Pairwise fun a b => LexEarlier a.2 b.2

theorem indices_sorted (xs : List α) :
    xs.zipIdx.Pairwise (fun a b => a.2 < b.2) := by
  rw [← List.pairwise_map (R := (· < ·)) (f := Prod.snd), List.zipIdx_map_snd]
  exact List.pairwise_lt_range' _ (by decide)

theorem emit_spec {token t r e : Nat} {ids : List Nat} :
    (e, t, r) ∈ emit token ids ↔ t = token ∧ ids[r]? = some e := by
  simp [emit, List.mk_mem_zipIdx_iff_getElem?]
  grind

theorem jobs_spec {t r e : Nat} {ys : Selection} :
    (e, t, r) ∈ jobs ys ↔ ∃ row, ys[t]? = some row ∧ row[r]? = some e := by
  simp [jobs, emit_spec, List.mk_mem_zipIdx_iff_getElem?]
  grind

theorem jobs_ordered (ys : Selection) : Ordered (jobs ys) := by
  unfold Ordered jobs
  apply List.pairwise_flatMap.mpr
  constructor
  · intro p _
    apply List.pairwise_map.mpr
    exact (indices_sorted p.1).imp fun h => .inr ⟨rfl, h⟩
  · apply (indices_sorted ys).imp
    intro a b ht x hx y hy
    have h₁ := (emit_spec.mp hx).1
    have h₂ := (emit_spec.mp hy).1
    exact .inl (h₁.symm ▸ h₂.symm ▸ ht)

theorem Ordered.origins_nodup {xs : List Job} (h : Ordered xs) :
    (xs.map Prod.snd).Nodup := by
  apply List.pairwise_map.mpr
  apply List.Pairwise.imp _ h
  intro a b he ee
  unfold LexEarlier at he
  rw [ee] at he
  simp at he

theorem Ordered.nodup {xs : List Job} (h : Ordered xs) : xs.Nodup := by
  have ho := List.pairwise_map.mp h.origins_nodup
  exact ho.imp fun ne eq => ne (congrArg Prod.snd eq)

/-- Filtering preserves token order, then rank order. -/
def bucket (xs : List Job) (e : Nat) : List Job := xs.filter (fun j => j.1 == e)

def block (cap : Nat) (xs : List Job) (e : Nat) : List (Option Origin) :=
  let group := bucket xs e
  (group.map fun j => some j.2) ++ List.replicate (cap - group.length) none

/-- This constructor never truncates. A short capacity leaves an oversized
row which the checker rejects. -/
def pack (n cap : Nat) (xs : List Job) : Grid :=
  (List.range n).map (block cap xs)

def unpad (e : Nat) (row : List (Option Origin)) : List Job :=
  row.filterMap fun o => o.map (fun key => (e, key))

def unpack (g : Grid) : List Job := g.zipIdx.flatMap fun p => unpad p.2 p.1

theorem unpad_block (xs : List Job) (cap e : Nat) :
    unpad e (block cap xs e) = bucket xs e := by
  simp [unpad, block, List.filterMap_map, Function.comp_def]
  induction xs with
  | nil => simp [bucket]
  | cons j xs ih =>
    by_cases h : j.1 = e
    · subst e
      simp [bucket] at ih ⊢
      exact ih
    · simp [bucket, h] at ih ⊢
      exact ih

theorem stable_bucket (ys : Selection) (cap e : Nat) :
    Ordered (unpad e (block cap (jobs ys) e)) := by
  rw [unpad_block]
  exact List.Pairwise.filter _ (jobs_ordered ys)

private theorem zip_range (n : Nat) :
    (List.range n).zipIdx = (List.range n).map (fun i => (i, i)) := by
  apply List.ext_getElem <;> simp

theorem unpack_pack (xs : List Job) (n cap : Nat) :
    unpack (pack n cap xs) = (List.range n).flatMap (bucket xs) := by
  simp [pack, unpack, List.zipIdx_map, zip_range, List.flatMap_map, unpad_block]

def InRange (n : Nat) (xs : List Job) : Prop := ∀ j ∈ xs, j.1 < n

theorem mem_bucket {xs : List Job} {e : Nat} {j : Job} :
    j ∈ bucket xs e ↔ j ∈ xs ∧ j.1 = e := by simp [bucket]

theorem unpack_perm {n : Nat} {ys : Selection} (ok : InRange n (jobs ys)) (cap : Nat) :
    (unpack (pack n cap (jobs ys))).Perm (jobs ys) := by
  rw [unpack_pack]
  apply (List.perm_ext_iff_of_nodup _ (jobs_ordered ys).nodup).mpr
  · intro j
    simp only [List.mem_flatMap, List.mem_range, mem_bucket]
    exact ⟨fun ⟨_, _, h, _⟩ => h, fun h => ⟨j.1, ok j h, h, rfl⟩⟩
  · apply List.pairwise_flatMap.mpr
    constructor
    · intro e _
      exact List.Pairwise.filter _ (jobs_ordered ys).nodup
    · apply List.pairwise_lt_range.imp
      intro a b hab x hx y hy eq
      apply Nat.ne_of_lt hab
      exact (mem_bucket.mp hx).2.symm.trans ((congrArg Prod.fst eq).trans (mem_bucket.mp hy).2)

def Fits (n cap : Nat) (xs : List Job) : Prop :=
  ∀ e ∈ List.range n, (bucket xs e).length ≤ cap

def rectangular (n cap : Nat) (g : Grid) : Bool :=
  g.length == n && g.all (fun row => row.length == cap)

theorem block_length (cap : Nat) (xs : List Job) (e : Nat) :
    (block cap xs e).length = max cap (bucket xs e).length := by
  simp only [block, List.length_append, List.length_map, List.length_replicate]
  omega

theorem rectangular_pack (n cap : Nat) (xs : List Job) :
    rectangular n cap (pack n cap xs) = true ↔ Fits n cap xs := by
  simp [rectangular, pack, List.all_eq_true, block_length, Fits]
  apply forall_congr'
  intro e
  apply forall_congr'
  intro _
  omega

/-- A certificate can be in any order *within* each expert row.
Padding may occur anywhere. Recover the expert from the physical row. -/
def check (n cap : Nat) (ys : Selection) (g : Grid) : Bool :=
  rectangular n cap g && decide ((unpack g).Perm (jobs ys))

theorem check_iff {g : Grid} {n cap : Nat} {ys : Selection} :
    check n cap ys g = true ↔ rectangular n cap g = true ∧ (unpack g).Perm (jobs ys) := by
  simp [check]

theorem canonical_iff {n cap : Nat} {ys : Selection} (ok : InRange n (jobs ys)) :
    check n cap ys (pack n cap (jobs ys)) = true ↔ Fits n cap (jobs ys) := by
  simp only [check_iff, rectangular_pack, unpack_perm ok, and_true]

theorem origin_exact {g : Grid} {n cap t r e : Nat} {ys : Selection}
    (v : check n cap ys g = true) :
    (e, t, r) ∈ unpack g ↔ ∃ row, ys[t]? = some row ∧ row[r]? = some e :=
  ((check_iff.mp v).2.mem_iff).trans jobs_spec

theorem no_duplicate_origin {g : Grid} {n cap : Nat} {ys : Selection}
    (v : check n cap ys g = true) :
    ((unpack g).map Prod.snd).Nodup :=
  ((check_iff.mp v).2.map Prod.snd).nodup_iff.mpr (jobs_ordered ys).origins_nodup

end Moe
