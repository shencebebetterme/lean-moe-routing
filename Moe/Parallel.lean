import Moe.Trace

/-!
# Expert parallelism

The two all-to-all calls exchange job IDs and scalar responses.
A job ID is its index in the token-major router output. The transport
uses stable peer buckets. Expert rows may be reordered internally.
-/

namespace Moe.EP

structure Event where
  input : List Int
  output : List Int
  send : List Nat
  recv : List Nat
  deriving DecidableEq, Repr

structure Rank where
  rank : Nat
  dispatch : Event
  back : Event
  deriving DecidableEq, Repr

structure Trace where
  k : Nat
  width : Nat
  perRank : Nat
  scores : Matrix
  sources : List Nat
  gates : Matrix
  responses : Matrix
  slots : List Grid
  observed : List Observed
  inverse : List Nat
  restored : List Int
  weights : List Int
  combined : List Int
  deriving Repr

namespace Trace

def world (t : Trace) := t.slots.length
def n (t : Trace) := t.world * t.perRank
def selected (t : Trace) := route t.n t.k t.scores
def work (t : Trace) := jobs t.selected
def grid (t : Trace) := t.slots.flatten

def shape (t : Trace) : Bool :=
  t.world ≥ 2 && t.perRank > 0 && t.k > 0 && t.k ≤ t.n && !t.scores.isEmpty &&
  [t.scores, t.gates, t.responses].all (fun m =>
    m.length == t.scores.length && m.all (fun row => row.length == t.n)) &&
  t.sources.length == t.scores.length && t.sources.all (· < t.world) &&
  t.slots.all (fun rows => rows.length == t.perRank) &&
  t.observed.length == t.world && t.observed.all (fun rows => rows.length == t.perRank)

/-- The global expert of local row l on rank r is r * perRank + l. -/
def segment (t : Trace) (src dst : Nat) : List (Job × Nat) :=
  t.work.zipIdx.filter fun p =>
    t.sources[p.1.2.1]? == some src && p.1.1 / t.perRank == dst

theorem segment_iff {t : Trace} {src dst i : Nat} {j : Job} :
    (j, i) ∈ t.segment src dst ↔
      t.work[i]? = some j ∧ t.sources[j.2.1]? = some src ∧ j.1 / t.perRank = dst := by
  simp [segment, List.mk_mem_zipIdx_iff_getElem?]

theorem expert_address {t : Trace} {src dst i : Nat} {j : Job}
    (h : (j, i) ∈ t.segment src dst) (p : 0 < t.perRank) :
    j.1 % t.perRank < t.perRank ∧ dst * t.perRank + j.1 % t.perRank = j.1 := by
  rw [← (segment_iff.mp h).2.2, Nat.mul_comm, Nat.div_add_mod]
  exact ⟨Nat.mod_lt _ p, rfl⟩

def read (m : Matrix) (j : Job) := lookup (m[j.2.1]?.getD []) j.1

/-- Reconstruct both endpoints and split vectors of each call from
the router and dense response oracle, independently of worker order. -/
def expected (t : Trace) (r : Nat) : Rank :=
  let peers := List.range t.world
  let outgoing := peers.map (t.segment r)
  let incoming := peers.map (fun s => t.segment s r)
  let ids := fun (l : List (Job × Nat)) => l.map fun p => Int.ofNat p.2
  let values := fun (l : List (Job × Nat)) => l.map fun p => read t.responses p.1
  let send := outgoing.map List.length
  let recv := incoming.map List.length
  ⟨r, ⟨ids outgoing.flatten, ids incoming.flatten, send, recv⟩,
      ⟨values incoming.flatten, values outgoing.flatten, recv, send⟩⟩

def transport (t : Trace) := (List.range t.world).map t.expected

/-- Pair transmitted IDs with the return payload on each source.
The inverse indexes their rank-major concatenation. -/
def wire (rs : List Rank) : List (Int × Int) :=
  rs.flatMap fun r => r.dispatch.input.zip r.back.output

def undo (t : Trace) (rs : List Rank) :=
  t.inverse.map fun i => (wire rs)[i]?

def ordered (t : Trace) :=
  t.restored.zipIdx.map fun p => some (Int.ofNat p.2, p.1)

abbrev Receipt := Job × Int × Int

def receipt (t : Trace) (j : Job) : Receipt :=
  (j, read t.gates j, read t.responses j)

def recovered (t : Trace) : List Receipt := t.work.zip (t.weights.zip t.restored)

def total (xs : List Receipt) (tok : Nat) :=
  ((xs.filter fun x => x.1.2.1 == tok).map fun x => x.2.1 * x.2.2).sum

def scatter (t : Trace) := (List.range t.selected.length).map (total t.recovered)

/-- Link recovered responses and observed weights to physical worker jobs,
including top-k positions and multiplicity. -/
def consistent (t : Trace) : Bool :=
  t.weights.length == t.work.length && t.restored.length == t.work.length &&
    decide (t.recovered.Perm ((unpack t.grid).map t.receipt))

def accept (t : Trace) (rs : List Rank) : Bool :=
  t.shape && check t.n t.width t.selected t.grid &&
  decide (t.observed.flatten = readings t.responses t.grid) &&
  decide (rs = t.transport) && decide (t.undo rs = t.ordered) &&
  t.consistent && decide (t.combined = t.scatter)

theorem transport_exact {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    rs = t.transport ∧ t.undo rs = t.ordered := by
  simp only [accept, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.2, h.1.1.2⟩

/-- An inverse entry selects the exact original ID and returned scalar.
Even a repeated scalar cannot disguise a swap of two job IDs. -/
theorem inverse_pair {t : Trace} {rs : List Rank} {i p : Nat} {v : Int}
    (h : t.accept rs = true) (hi : t.inverse[i]? = some p)
    (hv : t.restored[i]? = some v) : (wire rs)[p]? = some (Int.ofNat i, v) := by
  have e := congrArg (fun xs => xs[i]?) (transport_exact h).2
  simpa [undo, ordered, hi, List.getElem?_zipIdx, hv] using e

theorem slot_exact {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    check t.n t.width t.selected t.grid = true ∧
    t.observed.flatten = readings t.responses t.grid := by
  simp only [accept, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1.2, h.1.1.1.1.2⟩

theorem restored_jobs {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.recovered.Perm (t.work.map t.receipt) := by
  have g := (check_iff.mp (slot_exact h).1).2
  simp only [accept, consistent, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.2.2.trans (g.map t.receipt)

theorem total_eq {t : Trace} {xs : List Receipt} {tok : Nat}
    (p : xs.Perm ((unpack t.grid).map t.receipt)) :
    total xs tok = fromGrid (weighted t.gates t.responses) t.grid tok := by
  have hp := (p.filter (fun x => x.1.2.1 == tok)).map (fun x => x.2.1 * x.2.2)
  rw [List.filter_map, List.map_map] at hp
  refine (perm_sum hp).trans (congrArg List.sum (List.map_congr_left ?_))
  intro j hj
  have h : j.2.1 = tok := beq_iff_eq.mp (List.mem_filter.mp hj).2
  subst tok
  rfl

/-- The distributed result, reconstructed from unpermuted worker
responses and captured gate coefficients, equals a dense single-rank sum.
No comparison against the dense sum is needed in the checker. -/
theorem combined_exact {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.combined = reference (weighted t.gates t.responses) t.selected := by
  have g := (slot_exact h).1
  simp only [accept, consistent, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2, ← combine_eq g]
  exact List.map_congr_left fun _ _ => total_eq h.1.2.2

end Trace
end Moe.EP
