import Moe.Capacity
import Moe.Margin

/-!
# From accepted physical work to exact token values

The contribution can be any fixed integer function of token and expert.
For example, multiply a gate by one component of an expert's response.
Rank is intentionally absent, so a reorder of selected experts is harmless
if the contributions themselves stay fixed. No floating-point associativity
or model-specific property is assumed.
-/

namespace Moe

abbrev Value := Nat → Nat → Int

def weighted (gates responses : Matrix) : Value := fun t e =>
  lookup (gates[t]?.getD []) e * lookup (responses[t]?.getD []) e

def rowSum (f : Value) (t : Nat) (ids : List Nat) : Int :=
  (ids.map (f t)).sum

def reference (f : Value) (ys : Selection) : List Int :=
  ys.zipIdx.map fun p => rowSum f p.2 p.1

def fromGrid (f : Value) (g : Grid) (t : Nat) : Int :=
  let hits := (unpack g).filter (fun j => j.2.1 == t)
  (hits.map (fun j => f t j.1)).sum

def combine (f : Value) (g : Grid) (tokens : Nat) : List Int :=
  (List.range tokens).map (fromGrid f g)

theorem perm_sum {xs ys : List Int} (p : xs.Perm ys) : xs.sum = ys.sum := by
  induction p with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap a b l => simp only [List.sum_cons]; omega
  | trans _ _ ih jh => exact ih.trans jh

theorem emit_ordered (t : Nat) (ids : List Nat) : Ordered (emit t ids) := by
  apply List.pairwise_map.mpr
  exact (indices_sorted ids).imp fun h => .inr ⟨rfl, h⟩

/-- Read the selected experts of a token back from an arbitrary valid grid. -/
theorem select_back {g : Grid} {n cap t : Nat} {ys : Selection} {row : List Nat}
    (v : check n cap ys g = true) (hr : ys[t]? = some row) :
    ((unpack g).filter (fun j => j.2.1 == t)).Perm (emit t row) := by
  have hd := (check_iff.mp v).2.symm.nodup (jobs_ordered ys).nodup
  apply (List.perm_ext_iff_of_nodup (List.Pairwise.filter _ hd)
    (emit_ordered t row).nodup).mpr
  rintro ⟨e, tok, r⟩
  simp only [List.mem_filter, origin_exact v, beq_iff_eq, emit_spec]
  grind

theorem emit_experts (t : Nat) (row : List Nat) :
    (emit t row).map Prod.fst = row := by
  simp only [emit, List.map_map]
  exact List.zipIdx_map_fst _ _

theorem combine_row {g : Grid} {n cap t : Nat} {ys : Selection} {row : List Nat}
    (v : check n cap ys g = true) (hr : ys[t]? = some row) (f : Value) :
    fromGrid f g t = rowSum f t row := by
  have hp := (select_back v hr).map Prod.fst
  rw [emit_experts] at hp
  have he := perm_sum (hp.map (f t))
  simpa only [fromGrid, rowSum, List.map_map, Function.comp_def] using he

theorem combine_eq {g : Grid} {n cap : Nat} {ys : Selection}
    (v : check n cap ys g = true) (f : Value) :
    combine f g ys.length = reference f ys := by
  apply List.ext_getElem
  · simp [combine, reference]
  · intro i h₁ _
    have hi : i < ys.length := by simpa [combine] using h₁
    simpa [combine, reference] using combine_row v (List.getElem?_eq_getElem hi) f

/-- The set guarantee controls an exact sum under a fixed contribution
function. If the gates themselves are recomputed, this premise needs a
separate justification. -/
theorem stable_sum {n k ε : Nat} {s t : Score}
    (hk : k ≤ n) (ok : stable n k ε s = true) (perturb : Within n ε s t)
    (f : Value) (token : Nat) :
    rowSum f token (top n k s) = rowSum f token (top n k t) :=
  perm_sum (((stable_iff hk).mp ok t perturb).map (f token))

end Moe
