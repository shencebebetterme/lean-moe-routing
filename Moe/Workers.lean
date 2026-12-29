import Moe.Worker

/-!
# From source features to a weighted output

The worker path has no dense response input. It checks count, packet and
tagged return exchanges, physical expert parameters, live operands and both
MLP stages. The only check on the final output uses the *recorded* restored
values. The independence of the single-process reference is used in soundness.
-/

namespace Moe.Workers

inductive Verdict where
  | ok | shape | counts | dispatch | worker_model | worker_input | worker_hidden
  | worker_output | worker_scatter | return_path | inverse | gate | combine
  deriving DecidableEq

structure Trace where
  k : Nat
  perRank : Nat
  width : Nat
  scores : Matrix
  sources : List Nat
  gates : Matrix
  features : Matrix
  experts : List Expert
  workers : List Worker
  inverse : List Nat
  restored : List Int
  weights : List Int
  combined : List Int
  deriving DecidableEq

abbrev Ticket := Job × Nat

namespace Trace

def world (t : Trace) := t.workers.length
def peers (t : Trace) := List.range t.world
def n (t : Trace) := t.world * t.perRank
def worker (t : Trace) (r : Nat) := t.workers[r]?.getD default
def expert (t : Trace) (e : Nat) := t.experts[e]?.getD default
def input (t : Trace) (tok : Nat) := t.features[tok]?.getD []
def dim (t : Trace) := (t.input 0).length
def hidden (t : Trace) := (t.expert 0).bias.length
def selected (t : Trace) := route t.n t.k t.scores
def work (t : Trace) := jobs t.selected

def addresses (t : Trace) : Bool :=
  0 < t.perRank && t.sources.length == t.scores.length && t.sources.all (· < t.world)

def shape (t : Trace) : Bool :=
  t.addresses && t.world ≥ 2 && 0 < t.k && t.k ≤ t.n && 0 < t.width &&
  0 < t.dim && 0 < t.hidden && t.experts.length == t.n &&
  t.experts.all (·.shape t.dim t.hidden) &&
  t.features.length == t.scores.length && t.features.all (fun x => x.length == t.dim) &&
  t.gates.length == t.scores.length &&
  [t.gates, t.scores].all (fun m => m.all fun row => row.length == t.n) &&
  t.workers.all (fun w => w.rows.length == t.perRank &&
    w.rows.all fun row => row.slots.length == t.width)

def src (t : Trace) (a : Ticket) := t.sources[a.1.2.1]?.getD 0
def dst (t : Trace) (a : Ticket) := a.1.1 / t.perRank

def segment (t : Trace) (s d : Nat) :=
  t.work.zipIdx.filter fun a => t.src a == s && t.dst a == d

def incoming (t : Trace) (r : Nat) := t.peers.flatMap fun s => t.segment s r
def outgoing (t : Trace) (r : Nat) := t.peers.flatMap (t.segment r)

def packet (t : Trace) (a : Ticket) : Packet :=
  ⟨a.2, a.1.1 % t.perRank, t.input a.1.2.1⟩

def countsOK (t : Trace) (r : Nat) : Bool :=
  let w := t.worker r
  let send := t.peers.map fun d => (t.segment r d).length
  let recv := t.peers.map fun s => (t.segment s r).length
  let ones := List.replicate t.world 1
  w.rank == r && decide (w.counts = ⟨send, recv, ones, ones⟩) &&
    decide (w.dispatch.send = send.map (· * (t.dim + 2))) &&
    decide (w.dispatch.recv = recv.map (· * (t.dim + 2))) &&
    decide (w.back.send = recv.map (· * 2)) && decide (w.back.recv = send.map (· * 2))

def dispatchOK (t : Trace) (r : Nat) : Bool :=
  let w := t.worker r
  decide (w.dispatch.input = (t.outgoing r).map t.packet) &&
  decide (w.dispatch.output = (t.incoming r).map t.packet)

def modelOK (t : Trace) (r : Nat) : Bool :=
  decide ((t.worker r).rows.map Row.layer =
    (List.range t.perRank).map fun i => t.expert (r * t.perRank + i))

def wire (t : Trace) := t.peers.flatMap fun r => (t.worker r).back.output

/-- Global conservation of tagged replies plus source-local order by ID.
The theorem below derives the corresponding scalar at every position. -/
def returnOK (t : Trace) : Bool :=
  t.peers.all (fun r => let w := t.worker r
    decide (w.back.output.map Prod.fst = w.dispatch.input.map Packet.job)) &&
  decide (t.wire.Perm (t.peers.flatMap fun r => (t.worker r).back.input))

def inverseOK (t : Trace) : Bool :=
  t.restored.length == t.work.length &&
  decide ((t.inverse.map fun p => t.wire[p]?) =
    (t.restored.zipIdx.map fun (v, i) => some (i, v)))

def gate (t : Trace) (j : Job) := EP.Trace.read t.gates j

def scatter (t : Trace) :=
  let receipts := t.work.zip (t.weights.zip t.restored)
  (List.range t.selected.length).map (EP.Trace.total receipts)

def verdict (t : Trace) : Verdict :=
  if !t.shape then .shape
  else if !t.peers.all t.countsOK then .counts
  else if !t.peers.all t.dispatchOK then .dispatch
  else if !t.peers.all t.modelOK then .worker_model
  else if !t.peers.all (fun r => (t.worker r).gatherOK) then .worker_input
  else if !t.peers.all (fun r => (t.worker r).hiddenOK) then .worker_hidden
  else if !t.peers.all (fun r => (t.worker r).outputOK) then .worker_output
  else if !t.peers.all (fun r => (t.worker r).scatterOK) then .worker_scatter
  else if !t.returnOK then .return_path
  else if !t.inverseOK then .inverse
  else if t.weights ≠ t.work.map t.gate then .gate
  else if t.combined ≠ t.scatter then .combine
  else .ok

/-- Exhibit a numerical discrepancy in one live slot. The result gives the
job ID, receive offset, expected word and observed word, in that order. -/
def discrepancy (t : Trace) (stage : Verdict) (r localRow slot component : Nat) :
    Option (Nat × Nat × Int × Int) := do
  let w ← t.workers[r]?
  let row ← w.rows[localRow]?
  let some c ← row.slots[slot]? | none
  let (predicted, actual) ← match stage with
    | .worker_input => do
      let p ← w.dispatch.output[c.offset]?
      if p.job != c.job || p.row != localRow then none else some (p.features, c.features)
    | .worker_hidden => some (row.layer.activate c.features, c.hidden)
    | .worker_output => some ([row.layer.finish c.hidden], [c.value])
    | _ => none
  let a ← predicted[component]?
  let b ← actual[component]?
  if a == b then none else some (c.job, c.offset, a, b)

structure Valid (t : Trace) : Prop where
  shape : t.shape = true
  counts : ∀ r ∈ t.peers, t.countsOK r = true
  dispatch : ∀ r ∈ t.peers, t.dispatchOK r = true
  model : ∀ r ∈ t.peers, t.modelOK r = true
  gather : ∀ r ∈ t.peers, (t.worker r).gatherOK = true
  hidden : ∀ r ∈ t.peers, (t.worker r).hiddenOK = true
  output : ∀ r ∈ t.peers, (t.worker r).outputOK = true
  scatter : ∀ r ∈ t.peers, (t.worker r).scatterOK = true
  replies : t.returnOK = true
  inverse : t.inverseOK = true
  gate : t.weights = t.work.map t.gate
  combine : t.combined = t.scatter

private theorem test_iff {p : Prop} [Decidable p] {x y : Verdict} :
    (if p then x else y) = .ok ↔ (p ∧ x = .ok) ∨ (¬p ∧ y = .ok) := by
  by_cases h : p <;> simp [h]

theorem valid {t : Trace} (h : t.verdict = .ok) : t.Valid := by
  simp only [verdict, test_iff] at h
  simp at h
  obtain ⟨a, b, c, d, e, f, g, i, j, k, l, m⟩ := h
  exact ⟨a, b, c, d, e, f, g, i, j, k, l, m⟩

private theorem flatten_perm {xs : List α} {f g : α → List β}
    (h : ∀ x ∈ xs, (f x).Perm (g x)) :
    (xs.flatMap f).Perm (xs.flatMap g) := by
  induction xs with
  | nil => exact .nil
  | cons a xs ih =>
    rw [List.flatMap_cons, List.flatMap_cons]
    exact (h a List.mem_cons_self).append (ih fun x hx => h x (List.mem_cons_of_mem _ hx))

private theorem partition_perm {xs : List α} (key : α → Nat) {n : Nat}
    (unique : xs.Nodup) (bounded : ∀ x ∈ xs, key x < n) :
    ((List.range n).flatMap fun i => xs.filter (fun x => key x == i)).Perm xs := by
  apply (List.perm_ext_iff_of_nodup _ unique).mpr
  · intro x
    simp only [List.mem_flatMap, List.mem_range, List.mem_filter, beq_iff_eq]
    exact ⟨fun ⟨_, _, h, _⟩ => h, fun hx => ⟨_, bounded x hx, hx, rfl⟩⟩
  · apply List.pairwise_flatMap.mpr
    refine ⟨fun i _ => List.Pairwise.filter _ unique, ?_⟩
    apply List.pairwise_lt_range.imp
    intro a b lt x hx y hy eq
    subst y
    exact Nat.ne_of_lt lt ((beq_iff_eq.mp (List.mem_filter.mp hx).2).symm.trans
      (beq_iff_eq.mp (List.mem_filter.mp hy).2))

theorem Valid.addresses_ok {t : Trace} (h : t.Valid) :
    0 < t.perRank ∧ t.sources.length = t.scores.length ∧ ∀ i ∈ t.sources, i < t.world := by
  have hs := h.shape
  simp only [Trace.shape, Bool.and_eq_true] at hs
  have ha : t.addresses = true := by grind only
  simp [addresses] at ha
  exact ⟨ha.1.1, ha.1.2, ha.2⟩

theorem Valid.src_bound {t : Trace} (h : t.Valid) {a : Ticket}
    (ha : a ∈ t.work.zipIdx) : t.src a < t.world := by
  obtain ⟨_, size, range⟩ := h.addresses_ok
  obtain ⟨ids, hi, _⟩ := jobs_spec.mp (List.fst_mem_of_mem_zipIdx ha)
  have lt := (List.getElem?_eq_some_iff.mp hi).choose
  have hs : a.1.2.1 < t.sources.length := by simpa [selected, route, size] using lt
  simpa [src, List.getElem?_eq_getElem hs] using range _ (List.getElem_mem hs)

/-- Every job occurs once among all destination inputs, including the case of
empty peer buckets. The checker does not assume a global permutation. -/
theorem incoming_perm {t : Trace} (h : t.Valid) :
    (t.peers.flatMap t.incoming).Perm t.work.zipIdx := by
  have nodup : t.work.zipIdx.Nodup :=
    (indices_sorted _).imp fun lt eq => Nat.ne_of_lt lt (congrArg Prod.snd eq)
  have dstBound (a : Ticket) (ha : a ∈ t.work.zipIdx) : t.dst a < t.world :=
    (Nat.div_lt_iff_lt_mul h.addresses_ok.1).mpr
      (route_in_range _ _ _ _ (List.fst_mem_of_mem_zipIdx ha))
  refine List.Perm.trans ?_ (partition_perm t.dst nodup dstBound)
  apply flatten_perm
  intro r _
  have p := partition_perm (n := t.world) t.src
    (List.Pairwise.filter (fun a => t.dst a == r) nodup)
    (fun _ ha => h.src_bound (List.mem_filter.mp ha).1)
  simpa only [segment, incoming, peers, List.filter_filter] using p

/-- Evaluate directly on the source token and the global expert from top-k. -/
def expected (t : Trace) (a : Ticket) :=
  Run.compute (t.dst a) (t.packet a) (t.expert a.1.1)

def observed (t : Trace) := t.peers.flatMap fun r => (t.worker r).runs.map Prod.fst

def response (t : Trace) (j : Job) := (t.expert j.1).eval (t.input j.2.1)

def single (t : Trace) :=
  reference (fun i e => lookup (t.gates[i]?.getD []) e * (t.expert e).eval (t.input i)) t.selected

theorem local_to_global {t : Trace} (h : t.Valid) {r : Nat} (hr : r ∈ t.peers)
    {a : Ticket} (ha : a ∈ t.incoming r) :
    (t.worker r).compute (t.packet a) = t.expected a := by
  obtain ⟨s, _, hs⟩ := List.mem_flatMap.mp ha
  simp only [segment, List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hs
  have owner : t.dst a = r := hs.2.2
  have rankEq := h.counts r hr
  simp only [countsOK, Bool.and_eq_true, beq_iff_eq] at rankEq
  have layerEq := h.model r hr
  simp only [modelOK, decide_eq_true_eq] at layerEq
  have rowBound : (t.packet a).row < t.perRank := Nat.mod_lt _ h.addresses_ok.1
  have addr : r * t.perRank + (t.packet a).row = a.1.1 := by
    rw [← owner, Nat.mul_comm]
    exact Nat.div_add_mod _ _
  simp only [Worker.compute, expected, owner, rankEq.1.1.1.1.1, Worker.layer, layerEq,
    List.getElem?_map, List.getElem?_range rowBound, Option.map_some, addr, Option.getD_some]

/-- The per-rank physical run includes the local weight tensor and both
intermediate vectors. Its gather offset is also its return position. -/
theorem worker_exact {t : Trace} (h : t.Valid) {r : Nat} (hr : r ∈ t.peers) :
    (t.worker r).runs.Perm ((t.incoming r).map t.expected).zipIdx ∧
    (t.worker r).back.input = ((t.incoming r).map t.expected).map Run.reply := by
  have dispatch := h.dispatch r hr
  simp only [dispatchOK, Bool.and_eq_true, decide_eq_true_eq] at dispatch
  have reference : (t.worker r).dispatch.output.map (t.worker r).compute =
      (t.incoming r).map t.expected := by
    rw [dispatch.2, List.map_map]
    exact List.map_congr_left fun _ ha => local_to_global h hr ha
  have p := Worker.runs_exact (h.gather r hr) (h.hidden r hr) (h.output r hr)
  rw [← reference]
  exact ⟨p, Worker.back_exact p (h.scatter r hr)⟩

theorem observed_exact {t : Trace} (h : t.Valid) :
    t.observed.Perm (t.work.zipIdx.map t.expected) := by
  refine List.Perm.trans ?_ ((incoming_perm h).map t.expected)
  rw [observed, List.map_flatMap]
  apply flatten_perm
  intro r hr
  have p := (worker_exact h hr).1.map Prod.fst
  rwa [List.zipIdx_map_fst] at p

/-- Every tagged reply is the actual MLP value for its unique job. -/
theorem wire_perm {t : Trace} (h : t.Valid) :
    t.wire.Perm (t.work.zipIdx.map fun a => (a.2, t.response a.1)) := by
  have back := h.replies
  simp only [returnOK, Bool.and_eq_true, decide_eq_true_eq] at back
  refine back.2.trans (List.Perm.trans ?_
    ((incoming_perm h).map (fun a => (a.2, t.response a.1))))
  rw [List.map_flatMap]
  apply flatten_perm
  intro r hr
  rw [(worker_exact h hr).2, List.map_map]
  exact List.Perm.refl _

theorem reply_for {t : Trace} (h : t.Valid) {i : Nat} {v : Int}
    (hv : (i, v) ∈ t.wire) :
    ∃ j, t.work[i]? = some j ∧ v = t.response j := by
  obtain ⟨⟨j, id⟩, hj, eq⟩ := List.mem_map.mp ((wire_perm h).mem_iff.mp hv)
  cases eq
  exact ⟨j, List.mk_mem_zipIdx_iff_getElem?.mp hj, rfl⟩

/-- The source sees each reply in exactly the forward send order. The ID
comparison alone would not imply this statement about scalars. -/
theorem source_exact {t : Trace} (h : t.Valid) {r : Nat} (hr : r ∈ t.peers) :
    (t.worker r).back.output = (t.outgoing r).map fun a => (a.2, t.response a.1) := by
  have path := h.replies
  simp only [returnOK, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at path
  have ids := path.1 r hr
  have dispatch := h.dispatch r hr
  simp only [dispatchOK, Bool.and_eq_true, decide_eq_true_eq] at dispatch
  rw [dispatch.1, List.map_map] at ids
  let f := fun i : Nat => (i, (t.work[i]?.map t.response).getD 0)
  have identify : (t.worker r).back.output =
      ((t.worker r).back.output.map Prod.fst).map f := by
    rw [List.map_map]
    conv => lhs; rw [← List.map_id (t.worker r).back.output]
    apply List.map_congr_left
    rintro ⟨i, v⟩ hv
    obtain ⟨j, hj, rfl⟩ := reply_for h (i := i) (v := v) (List.mem_flatMap.mpr ⟨r, hr, hv⟩)
    simp [f, hj]
  rw [identify, ids, List.map_map]
  apply List.map_congr_left
  rintro ⟨j, i⟩ ha
  obtain ⟨_, _, hm⟩ := List.mem_flatMap.mp ha
  have hj := List.mk_mem_zipIdx_iff_getElem?.mp (List.mem_filter.mp hm).1
  simp [packet, f, hj]

theorem inverse_length {t : Trace} (h : t.Valid) :
    t.inverse.length = t.restored.length ∧ t.restored.length = t.work.length := by
  have hinv := h.inverse
  simp only [inverseOK, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hinv
  exact ⟨by simpa using congrArg List.length hinv.2, hinv.1⟩

theorem inverse_pair {t : Trace} (h : t.Valid) {i : Nat} (hi : i < t.inverse.length) :
    ∃ v, t.wire[t.inverse[i]]? = some (i, v) ∧ t.restored[i]? = some v := by
  have hinv := h.inverse
  simp only [inverseOK, Bool.and_eq_true, decide_eq_true_eq] at hinv
  have hv : i < t.restored.length := by rwa [← (inverse_length h).1]
  refine ⟨t.restored[i], ?_, List.getElem?_eq_getElem hv⟩
  have e := congrArg (fun xs => xs[i]?) hinv.2
  simpa [List.getElem?_zipIdx, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hv] using e

/-- Every physical reply position is used exactly once. -/
theorem inverse_perm {t : Trace} (h : t.Valid) :
    t.inverse.Perm (List.range t.wire.length) := by
  have unique : t.inverse.Nodup := by
    apply List.pairwise_iff_getElem.mpr
    intro i j hi hj lt eq
    obtain ⟨_, x, _⟩ := inverse_pair h hi
    obtain ⟨_, y, _⟩ := inverse_pair h hj
    rw [eq, y] at x
    exact Nat.ne_of_lt lt (congrArg Prod.fst (Option.some.inj x.symm))
  have sub : t.inverse ⊆ List.range t.wire.length := by
    intro p hp
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hp
    obtain ⟨_, hit, _⟩ := inverse_pair h hi
    exact List.mem_range.mpr (List.getElem?_eq_some_iff.mp hit).choose
  have len : t.wire.length = t.inverse.length := by
    rw [(wire_perm h).length_eq, List.length_map, List.length_zipIdx,
      (inverse_length h).1, (inverse_length h).2]
  apply (List.perm_ext_iff_of_nodup unique List.nodup_range).mpr
  intro p
  refine ⟨fun hp => sub hp, fun hp => ?_⟩
  apply Classical.byContradiction
  intro miss
  have bound := (List.nodup_cons.mpr ⟨miss, unique⟩).length_le_of_subset
    (List.cons_subset.mpr ⟨hp, sub⟩)
  simp [len] at bound
  omega

theorem restored_exact {t : Trace} (h : t.Valid) :
    t.restored = t.work.map t.response := by
  obtain ⟨len, size⟩ := inverse_length h
  apply List.ext_getElem
  · rw [size, List.length_map]
  intro i hi _
  obtain ⟨v, wire, found⟩ := inverse_pair h (show i < t.inverse.length by rwa [len])
  obtain ⟨j, job, hv⟩ := reply_for h (List.mem_of_getElem? wire)
  have bound : i < t.work.length := by rwa [← size]
  rw [List.getElem?_eq_getElem hi] at found
  rw [List.getElem?_eq_getElem bound] at job
  rw [List.getElem_map, Option.some.inj found, Option.some.inj job, hv]

private theorem model_size {t : Trace} (h : t.Valid) : t.experts.length = t.n := by
  have sh := h.shape
  simp only [shape, Bool.and_eq_true, beq_iff_eq] at sh
  grind only

/-- A single live slot can be traced all the way back to its source rank.
The same source index is used on both sides of the return exchange. -/
def Linked (t : Trace) (r offset : Nat) (x : Run) : Prop :=
  let e := r * t.perRank + x.packet.row
  x.rank = r ∧ x.packet.row < t.perRank ∧
  (t.worker r).dispatch.output[offset]? = some x.packet ∧
  (t.worker r).back.input[offset]? = some x.reply ∧
  t.experts[e]? = some x.layer ∧
  x.hidden = x.layer.activate x.packet.features ∧ x.value = x.layer.finish x.hidden ∧
  t.restored[x.packet.job]? = some x.value ∧
  ∃ s tok pos out : Nat, s ∈ t.peers ∧ t.sources[tok]? = some s ∧
    t.work[x.packet.job]? = some (e, tok, pos) ∧
    (t.selected[tok]?.bind fun ids => ids[pos]?) = some e ∧
    t.features[tok]? = some x.packet.features ∧
    (t.worker s).dispatch.input[out]? = some x.packet ∧
    (t.worker s).back.output[out]? = some x.reply

theorem slot_provenance {t : Trace} (h : t.Valid) {r : Nat} (hr : r ∈ t.peers)
    {x : Run} {i : Nat} (hx : (x, i) ∈ (t.worker r).runs) :
    t.Linked r i x := by
  obtain ⟨runs, back⟩ := worker_exact h hr
  have hit := List.mk_mem_zipIdx_iff_getElem?.mp (runs.mem_iff.mp hx)
  rw [List.getElem?_map] at hit
  obtain ⟨a, ha, rfl⟩ := Option.map_eq_some_iff.mp hit
  obtain ⟨s, hs, seg⟩ := List.mem_flatMap.mp (List.mem_of_getElem? ha)
  have out : a ∈ t.outgoing s := List.mem_flatMap.mpr ⟨r, hr, seg⟩
  obtain ⟨p, hp⟩ := List.mem_iff_getElem?.mp out
  simp only [segment, List.mem_filter, Bool.and_eq_true, beq_iff_eq] at seg
  have job : t.work[a.2]? = some a.1 := List.mk_mem_zipIdx_iff_getElem?.mp seg.1
  have jmem := List.mem_of_getElem? job
  obtain ⟨ids, tok, pos⟩ := jobs_spec.mp jmem
  have lt : a.1.2.1 < t.scores.length := by
    simpa [selected, route] using (List.getElem?_eq_some_iff.mp tok).choose
  have sh := h.shape
  simp only [shape, Bool.and_eq_true, beq_iff_eq] at sh
  have bound : a.1.1 < t.experts.length := by
    rw [model_size h]
    exact route_in_range _ _ _ _ jmem
  have fbound : a.1.2.1 < t.features.length := by
    rwa [show t.features.length = t.scores.length by grind only]
  have sbound : a.1.2.1 < t.sources.length := by rwa [h.addresses_ok.2.1]
  have numbered : r * t.perRank + a.1.1 % t.perRank = a.1.1 := by
    rw [← seg.2.2, Nat.mul_comm]
    exact Nat.div_add_mod _ _
  have receive := h.dispatch r hr
  have send := h.dispatch s hs
  simp only [dispatchOK, Bool.and_eq_true, decide_eq_true_eq] at receive send
  have origin : t.sources[a.1.2.1]? = some s := by
    simpa [src, List.getElem?_eq_getElem sbound] using seg.2.1
  refine ⟨seg.2.2, Nat.mod_lt _ h.addresses_ok.1, ?_, ?_, ?_, rfl, rfl, ?_,
    s, a.1.2.1, a.1.2.2, p, hs, origin, ?_, ?_, ?_, ?_, ?_⟩
  · rw [receive.2, List.getElem?_map, ha]
    rfl
  · rw [back, List.getElem?_map, List.getElem?_map, ha]
    rfl
  · simp only [expected, Run.compute, packet, numbered, expert, List.getElem?_eq_getElem bound,
      Option.getD_some]
  · rw [restored_exact h, List.getElem?_map]
    change (t.work[a.2]?).map t.response = _
    rw [job]
    rfl
  · simpa only [expected, Run.compute, packet, numbered] using job
  · simp only [expected, Run.compute, packet, numbered, tok, Option.bind_some]
    exact pos
  · simp only [expected, Run.compute, packet, input, List.getElem?_eq_getElem fbound,
      Option.getD_some]
  · rw [send.1, List.getElem?_map, hp]
    rfl
  · rw [source_exact h hs, List.getElem?_map, hp]
    rfl

def receipt (t : Trace) (j : Job) : EP.Trace.Receipt := (j, t.gate j, t.response j)

theorem sum_token {t : Trace} {tok : Nat} {ids : List Nat} (hi : t.selected[tok]? = some ids) :
    EP.Trace.total (t.work.map t.receipt) tok =
      rowSum (fun i e => lookup (t.gates[i]?.getD []) e * (t.expert e).eval (t.input i)) tok ids := by
  have group : (t.work.filter fun j => j.2.1 == tok).Perm (emit tok ids) := by
    apply (List.perm_ext_iff_of_nodup (List.Pairwise.filter _ (jobs_ordered _).nodup)
      (emit_ordered _ _).nodup).mpr
    rintro ⟨e, t', i⟩
    simp only [List.mem_filter, jobs_spec, beq_iff_eq, emit_spec]
    grind
  rw [EP.Trace.total, List.filter_map, List.map_map]
  have p := group.map (fun j => (t.receipt j).2.1 * (t.receipt j).2.2)
  refine (perm_sum p).trans ?_
  unfold rowSum
  conv => rhs; rw [← emit_experts tok ids, List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  rintro ⟨e, i, pos⟩ h
  have eq := (emit_spec.mp h).1
  subst i
  rfl

theorem combined_exact {t : Trace} (h : t.Valid) : t.combined = t.single := by
  have pair := List.zip_map' (l := t.work) (f := id) (g := fun j => (t.gate j, t.response j))
  rw [List.map_id] at pair
  rw [h.combine, scatter, h.gate, restored_exact h, List.zip_map', pair]
  change (List.range t.selected.length).map (EP.Trace.total (t.work.map t.receipt)) = t.single
  apply List.ext_getElem
  · simp [single, reference]
  · intro i hi _
    have lt : i < t.selected.length := by simpa using hi
    simpa [single, reference] using sum_token (t := t) (List.getElem?_eq_getElem lt)

/-- The physical observations, inverse, restored values and final outputs
follow from the checked sparse path. No precomputed response table is supplied. -/
theorem sound {t : Trace} (h : t.verdict = .ok) :
    t.combined = t.single ∧
    t.restored = t.work.map t.response ∧
    t.inverse.Perm (List.range t.wire.length) ∧
    t.observed.Perm (t.work.zipIdx.map t.expected) := by
  have pass := valid h
  exact ⟨combined_exact pass, restored_exact pass, inverse_perm pass, observed_exact pass⟩

/-- Two accepted executions of the same router and MLP agree even if source
placement, world size, experts per rank, slot order and padding all change.
In particular, no fixed expert address or common inverse is assumed. -/
theorem redistribute {a b : Trace} (ha : a.verdict = .ok) (hb : b.verdict = .ok)
    (k : a.k = b.k) (scores : a.scores = b.scores) (gates : a.gates = b.gates)
    (features : a.features = b.features) (experts : a.experts = b.experts) :
    a.combined = b.combined ∧ a.restored = b.restored := by
  have h₁ := valid ha
  have h₂ := valid hb
  have size : a.n = b.n := by rw [← model_size h₁, ← model_size h₂, experts]
  have selections : a.selected = b.selected := by rw [selected, selected, size, k, scores]
  have layer : a.expert = b.expert := by funext i; rw [expert, expert, experts]
  have tokens : a.input = b.input := by funext i; rw [input, input, features]
  constructor
  · rw [combined_exact h₁, combined_exact h₂, single, single, gates, layer, tokens, selections]
  · have responseEq : a.response = b.response := by
      funext j
      rw [response, response, layer, tokens]
    rw [restored_exact h₁, restored_exact h₂, work, work, selections, responseEq]

end Trace
end Moe.Workers
