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

/-- Only check the captured coefficients and the length of the response buffer.
The values of restored responses are established via the wire and inverse. -/
def consistent (t : Trace) : Bool :=
  decide (t.weights = t.work.map (read t.gates)) && t.restored.length == t.work.length

def accept (t : Trace) (rs : List Rank) : Bool :=
  t.shape && check t.n t.width t.selected t.grid &&
  decide (t.observed.flatten = readings t.responses t.grid) &&
  decide (rs = t.transport) && decide (t.undo rs = t.ordered) &&
  t.consistent && decide (t.combined = t.scatter)

theorem shape_exact {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.shape = true := by
  simp only [accept, Bool.and_eq_true] at h
  exact h.1.1.1.1.1.1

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

private theorem flatten_at {xs : List (List α)} {m l : Nat} (r : Nat)
    (size : ∀ x ∈ xs, x.length = m) (hl : l < m) :
    xs.flatten[r * m + l]? = xs[r]?.bind (·[l]?) := by
  induction xs generalizing r with
  | nil => simp
  | cons x xs ih =>
    have hx := size x List.mem_cons_self
    rw [List.flatten_cons]
    cases r with
    | zero =>
      rw [Nat.zero_mul, Nat.zero_add, List.getElem?_append_left (hx.symm ▸ hl)]
      rfl
    | succ r =>
      rw [Nat.succ_mul, List.getElem?_append_right (by omega), List.getElem?_cons_succ,
        show r * m + m + l - x.length = r * m + l by omega]
      exact ih r fun y hy => size y (List.mem_cons_of_mem _ hy)

/-- Bind each physical rank, local expert row and slot to the selected global
expert and its observed response. Padding forces an absent reading. -/
theorem worker_cell {t : Trace} {rs : List Rank} {r l offset : Nat}
    {rows : Grid} {row : List (Option Origin)} {cell : Option Origin}
    (h : t.accept rs = true) (hr : t.slots[r]? = some rows)
    (hl : rows[l]? = some row) (hc : row[offset]? = some cell) :
    let e := r * t.perRank + l
    (t.observed[r]?.bind fun obs => obs[l]?.bind (·[offset]?)) =
      some (cell.map fun key => lookup (t.responses[key.1]?.getD []) e) ∧
    (∀ key, cell = some key →
      ∃ ids, t.selected[key.1]? = some ids ∧ ids[key.2]? = some e) := by
  have hs := shape_exact h
  simp only [shape, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at hs
  have slots := hs.1.1.2
  have readingsSize := hs.2
  have lt : l < t.perRank := by
    rw [← slots rows (List.mem_of_getElem? hr)]
    exact (List.getElem?_eq_some_iff.mp hl).choose
  have hg : t.grid[r * t.perRank + l]? = some row := by
    rw [grid, flatten_at r slots lt, hr]
    exact hl
  intro e
  constructor
  · have ho := congrArg (fun xs => xs[e]?.bind (·[offset]?)) (slot_exact h).2
    rw [show t.observed.flatten[e]? = _ from flatten_at r readingsSize lt] at ho
    simpa [e, Option.bind_assoc, readings, List.getElem?_zipIdx, hg, hc] using ho
  · intro key live
    apply (origin_exact (slot_exact h).1).mp
    refine List.mem_flatMap.mpr ⟨(row, e), List.mk_mem_zipIdx_iff_getElem?.mpr hg, ?_⟩
    exact List.mem_filterMap.mpr ⟨cell, List.mem_of_getElem? hc, by simp [live]⟩

/-- Source-major order, with a stable bucket per destination. -/
def rankMajor (t : Trace) :=
  (List.range t.world).flatMap fun s => (List.range t.world).flatMap (t.segment s)

theorem rankMajor_perm {t : Trace} (h : t.shape = true) :
    t.rankMajor.Perm t.work.zipIdx := by
  have hn : t.work.zipIdx.Nodup :=
    (indices_sorted _).imp fun lt eq => Nat.ne_of_lt lt (congrArg Prod.snd eq)
  apply (List.perm_ext_iff_of_nodup _ hn).mpr
  · rintro ⟨j, i⟩
    simp only [rankMajor, List.mem_flatMap, List.mem_range, segment_iff,
      List.mk_mem_zipIdx_iff_getElem?]
    constructor
    · exact fun ⟨_, _, _, _, hj, _⟩ => hj
    intro hj
    have hw := List.mem_of_getElem? hj
    have he := route_in_range t.n t.k t.scores j hw
    obtain ⟨_, hr, _⟩ := jobs_spec.mp hw
    have ht := (List.getElem?_eq_some_iff.mp hr).choose
    simp only [selected, route, List.length_map] at ht
    simp only [shape, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
    have hs : t.sources.length = t.scores.length := by grind only
    have hp : 0 < t.perRank := by grind only
    have hi : j.2.1 < t.sources.length := by rw [hs]; exact ht
    exact ⟨_, h.1.1.1.2 _ (List.getElem_mem hi), _, (Nat.div_lt_iff_lt_mul hp).mpr he,
      hj, List.getElem?_eq_getElem hi, rfl⟩
  · apply List.pairwise_flatMap.mpr
    constructor
    · intro s _
      apply List.pairwise_flatMap.mpr
      constructor
      · exact fun _ _ => List.Pairwise.filter _ hn
      · apply List.pairwise_lt_range.imp
        intro a b lt x hx y hy eq
        subst y
        exact Nat.ne_of_lt lt ((segment_iff.mp hx).2.2.symm.trans (segment_iff.mp hy).2.2)
    · apply List.pairwise_lt_range.imp
      intro a b lt x hx y hy eq
      subst y
      obtain ⟨_, _, e⟩ := List.mem_flatMap.mp hx
      obtain ⟨_, _, f⟩ := List.mem_flatMap.mp hy
      exact Nat.ne_of_lt lt (Option.some.inj
        ((segment_iff.mp e).2.1.symm.trans (segment_iff.mp f).2.1))

/-- Match the forward ID and the scalar at the same offset of the reverse
exchange. Every router job occurs once, including jobs with equal values. -/
theorem wire_perm {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    (wire rs).Perm (t.work.zipIdx.map fun p => (Int.ofNat p.2, read t.responses p.1)) := by
  rw [(transport_exact h).1]
  suffices wire t.transport =
      t.rankMajor.map (fun p => (Int.ofNat p.2, read t.responses p.1)) from
    this ▸ (rankMajor_perm (shape_exact h)).map _
  rw [wire, transport, List.flatMap_map, rankMajor, List.map_flatMap]
  simp only [expected, List.zip_map', List.flatMap_def]

theorem buffer_exact {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.weights = t.work.map (read t.gates) ∧ t.restored.length = t.work.length := by
  simp only [accept, consistent, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact h.1.2

theorem inverse_length {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.inverse.length = t.restored.length := by
  simpa [undo, ordered] using congrArg List.length (transport_exact h).2

/-- The recorded inverse uses every physical position exactly once. -/
theorem inverse_perm {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.inverse.Perm (List.range (wire rs).length) := by
  have hit (i : Nat) (hi : i < t.inverse.length) :
      ∃ v, (wire rs)[t.inverse[i]]? = some (Int.ofNat i, v) := by
    have hv : i < t.restored.length := by rwa [← inverse_length h]
    exact ⟨_, inverse_pair h (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hv)⟩
  have hn : t.inverse.Nodup := by
    apply List.pairwise_iff_getElem.mpr
    intro i j hi hj lt eq
    obtain ⟨_, a⟩ := hit i hi
    obtain ⟨_, b⟩ := hit j hj
    rw [eq, b] at a
    simp at a
    omega
  have sub : t.inverse ⊆ List.range (wire rs).length := by
    intro p hp
    obtain ⟨i, hi⟩ := List.mem_iff_getElem?.mp hp
    obtain ⟨lt, rfl⟩ := List.getElem?_eq_some_iff.mp hi
    exact List.mem_range.mpr (List.getElem?_eq_some_iff.mp (hit i lt).choose_spec).choose
  have len : (wire rs).length = t.inverse.length := by
    rw [(wire_perm h).length_eq, List.length_map, List.length_zipIdx, inverse_length h,
      (buffer_exact h).2]
  apply (List.perm_ext_iff_of_nodup hn List.nodup_range).mpr
  intro p
  refine ⟨fun hp => sub hp, fun hp => ?_⟩
  apply Classical.byContradiction
  intro miss
  have tooMany := (List.nodup_cons.mpr ⟨miss, hn⟩).length_le_of_subset
    (List.cons_subset.mpr ⟨hp, sub⟩)
  simp [len] at tooMany
  omega

/-- Each unpermuted scalar comes from the response paired with *its* ID on
the source wire. There is no check against a precomputed restored list. -/
theorem restored_exact {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.restored = t.work.map (read t.responses) := by
  apply List.ext_getElem
  · rw [List.length_map, (buffer_exact h).2]
  intro i hi _
  have hp : i < t.inverse.length := by rwa [inverse_length h]
  have pair := inverse_pair h (List.getElem?_eq_getElem hp) (List.getElem?_eq_getElem hi)
  have mem := (wire_perm h).mem_iff.mp (List.mem_of_getElem? pair)
  obtain ⟨⟨j, id⟩, hj, eq⟩ := List.mem_map.mp mem
  simp only [Prod.mk.injEq] at eq
  rw [Int.ofNat.inj eq.1] at hj
  obtain ⟨_, rfl⟩ := List.getElem?_eq_some_iff.mp (List.mk_mem_zipIdx_iff_getElem?.mp hj)
  rw [List.getElem_map]
  exact eq.2.symm

theorem recovered_exact {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.recovered = t.work.map t.receipt := by
  rw [recovered, (buffer_exact h).1, restored_exact h, List.zip_map']
  have same := List.zip_map' (l := t.work) (f := id)
    (g := fun j => (read t.gates j, read t.responses j))
  rw [List.map_id] at same
  exact same

theorem restored_jobs {t : Trace} {rs : List Rank} (h : t.accept rs = true) :
    t.recovered.Perm (t.work.map t.receipt) :=
  (recovered_exact h) ▸ List.Perm.refl _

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
  have receipts := (restored_jobs h).trans ((check_iff.mp g).2.symm.map t.receipt)
  simp only [accept, Bool.and_eq_true, decide_eq_true_eq] at h
  rw [h.2, ← combine_eq g]
  exact List.map_congr_left fun _ _ => total_eq receipts

end Trace
end Moe.EP
