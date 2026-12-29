import Moe.Parallel

/-!
# An integer MLP at one physical expert

A dispatch packet carries a job ID, destination-local row and source features.
A live slot records the actual input, post-ReLU vector, scalar result and the
offset used for the gather and inverse scatter. The two permutations preserve
the offset even when the features or responses happen to agree.
-/

namespace Moe.Workers

def dot (a b : List Int) : Int := (List.zipWith (· * ·) a b).sum

structure Expert where
  up : Matrix
  bias : List Int
  down : List Int
  shift : Int
  deriving DecidableEq, Inhabited

def Expert.shape (e : Expert) (d h : Nat) : Bool :=
  e.up.length == h && e.up.all (fun row => row.length == d) &&
  e.bias.length == h && e.down.length == h

def Expert.activate (e : Expert) (x : List Int) : List Int :=
  List.zipWith (fun w b => max 0 (dot w x + b)) e.up e.bias

def Expert.finish (e : Expert) (h : List Int) : Int := dot e.down h + e.shift

def Expert.eval (e : Expert) (x : List Int) := e.finish (e.activate x)

structure Packet where
  job : Nat
  row : Nat
  features : List Int
  deriving DecidableEq

abbrev Reply := Nat × Int

structure Exchange (α : Type) where
  input : List α
  output : List α
  send : List Nat
  recv : List Nat
  deriving DecidableEq, Inhabited

structure Cell where
  offset : Nat
  job : Nat
  features : List Int
  hidden : List Int
  value : Int
  deriving DecidableEq

structure Row where
  layer : Expert
  slots : List (Option Cell)
  deriving DecidableEq

structure Worker where
  rank : Nat
  counts : Exchange Nat
  dispatch : Exchange Packet
  back : Exchange Reply
  rows : List Row
  deriving Inhabited, DecidableEq

/-- Independently interpretable record of one MLP evaluation. -/
structure Run where
  rank : Nat
  packet : Packet
  layer : Expert
  hidden : List Int
  value : Int
  deriving DecidableEq

def Run.reply (x : Run) : Reply := (x.packet.job, x.value)

def Run.compute (rank : Nat) (p : Packet) (e : Expert) : Run :=
  ⟨rank, p, e, e.activate p.features, e.eval p.features⟩

theorem indexed_perm_eq {xs ys : List α} (h : xs.zipIdx.Perm ys.zipIdx) : xs = ys := by
  apply List.ext_getElem?
  intro i
  have same (x : α) : xs[i]? = some x ↔ ys[i]? = some x := by
    rw [← List.mk_mem_zipIdx_iff_getElem?, ← List.mk_mem_zipIdx_iff_getElem?]
    exact h.mem_iff
  cases a : xs[i]? with
  | some x => exact ((same x).mp a).symm
  | none =>
    cases b : ys[i]? with
    | none => rfl
    | some x => exact a.symm.trans ((same x).mpr b)

namespace Worker

def layer (w : Worker) (i : Nat) := ((w.rows.map Row.layer)[i]?).getD default

def runs (w : Worker) : List (Run × Nat) :=
  w.rows.zipIdx.flatMap fun (row, i) => row.slots.filterMap fun slot =>
    slot.map fun c => (⟨w.rank, ⟨c.job, i, c.features⟩, row.layer, c.hidden, c.value⟩, c.offset)

/-- Determine each expert from its physical worker row. -/
theorem physical_layer {w : Worker} {x : Run × Nat} (hx : x ∈ w.runs) :
    x.1.rank = w.rank ∧ x.1.layer = w.layer x.1.packet.row := by
  obtain ⟨⟨row, i⟩, hi, hs⟩ := List.mem_flatMap.mp hx
  have atRow := List.mk_mem_zipIdx_iff_getElem?.mp hi
  obtain ⟨slot, _, he⟩ := List.mem_filterMap.mp hs
  cases slot with
  | none => contradiction
  | some c =>
    cases Option.some.inj he
    simp [layer, atRow]

def compute (w : Worker) (p : Packet) := Run.compute w.rank p (w.layer p.row)

def gatherOK (w : Worker) : Bool :=
  decide ((w.runs.map (Prod.map Run.packet id)).Perm w.dispatch.output.zipIdx)

def hiddenOK (w : Worker) : Bool :=
  w.runs.all fun (x, _) => decide (x.hidden = x.layer.activate x.packet.features)

def outputOK (w : Worker) : Bool :=
  w.runs.all fun (x, _) => decide (x.value = x.layer.finish x.hidden)

def scatterOK (w : Worker) : Bool :=
  decide ((w.runs.map (Prod.map Run.reply id)).Perm w.back.input.zipIdx)

/-- Each live worker slot evaluates precisely the packet at its offset. -/
theorem runs_exact {w : Worker}
    (hg : w.gatherOK = true) (hh : w.hiddenOK = true) (ho : w.outputOK = true) :
    w.runs.Perm (w.dispatch.output.map w.compute).zipIdx := by
  simp only [gatherOK, hiddenOK, outputOK, decide_eq_true_eq, List.all_eq_true] at hg hh ho
  have p := hg.map (Prod.map w.compute id)
  rw [List.map_zipIdx, List.map_map] at p
  have self : w.runs.map (Prod.map w.compute id ∘ Prod.map Run.packet id) = w.runs := by
    conv => rhs; rw [← List.map_id w.runs]
    apply List.map_congr_left
    intro x hx
    obtain ⟨hr, he⟩ := physical_layer hx
    have h := hh x hx
    have v := ho x hx
    simp only [Function.comp_apply, Prod.map, id_eq, compute, Run.compute, Expert.eval]
    rw [← hr, ← he, ← h, ← v]
  rwa [self] at p

/-- Both the ID and the value must return to the original receive offset. -/
theorem back_exact {w : Worker}
    (p : w.runs.Perm (w.dispatch.output.map w.compute).zipIdx)
    (hs : w.scatterOK = true) :
    w.back.input = (w.dispatch.output.map w.compute).map Run.reply := by
  have q := p.map (Prod.map Run.reply id)
  rw [List.map_zipIdx] at q
  exact indexed_perm_eq ((of_decide_eq_true hs).symm.trans q)

end Worker
end Moe.Workers
