# What the kernel checks

Proofs over integer scores, capacities and typed records use Lean's
standard library. The CLI credits no proof to a solver,
native executable or recorded backend result.

## 1. A total ranking and sharp margins

[Ranking.lean](../Moe/Ranking.lean) defines a total preorder by descending
score, then ascending expert ID. `arrange_sorted` and `arrange_perm`
prove sortedness and preservation of the input multiset. The kernel
evaluates a structurally recursive insertion sort on small literals.
`arrange_eq_fast` proves equality to Lean's merge sort and lets the
compiler use it. `top_nodup`, `top_length` and `top_bound` prove that the
first K assignments give distinct in-range expert IDs with the desired size
when K ≤ E.

`perm_iff` splits the ranked list into selected and excluded sets. A new
ranking preserves the selected set if and only if all old selected IDs
still precede every excluded ID. [Margin.lean](../Moe/Margin.lean) proves
`robust_iff_adverse` by simultaneously depressing selected scores by ε
and raising excluded scores by ε. This adverse perturbation preserves
the order within each group. It suffices to test their shared boundary.

Let the last selected ID be i, the first excluded ID j and the gap d.
The first failing radius is ⌊d/2⌋ + 1 when i < j and ⌈d/2⌉ when i > j.
The difference accounts for who wins at equality. `stable_iff` proves
the Boolean test equivalent to universal set stability. `unstable_witness`
gives a constructive counterexample. If K = E there is no boundary, so
the selected set is stable for any ε. A selected pair can still change
order. Slot-specific gate coefficients would require a stronger contract.

## 2. Source identity and capacity

[Dispatch.lean](../Moe/Dispatch.lean) enumerates source jobs in token and
rank order. `jobs_spec` characterizes membership by indexed reads and
`jobs_ordered` proves strict order. `unpad_block` returns exactly the
filtered source sequence. `unpack_perm` proves the decoded canonical
dispatch is a permutation of the source jobs for any in-range selection.

The checker admits arbitrary worker order subject to two conditions.
The physical array has exactly E rows each of length C, and its decoded
live jobs are a permutation of all source jobs. The decoding step recovers
the expert from its physical row. `origin_exact` and `no_duplicate_origin`
force every origin to appear once at the expected expert.
`check_fits` in [Capacity.lean](../Moe/Capacity.lean) proves every accepted
grid bounds every expert load by C. `feasible` gives the converse using
canonical packing. Oversized groups are never truncated.

## 3. Exact minimum capacity under perturbation

[RobustCapacity.lean](../Moe/RobustCapacity.lean) first proves
`mem_iff_rank`. An expert enters the top K exactly when fewer than K
experts precede it. Fix one target expert e. Raise its score by ε and
lower all other scores by ε. If the target is selected in any admissible
row, it remains selected under this perturbation (`favor_max`).
Applying this change to every row at once yields an admissible batch
that realizes the upper bound for e.

- `peak_load_le` bounds e's load in every nearby batch.
- `peak_load_attained` exhibits e's exact load in its stress batch.
- `robust_capacity_iff` combines the two with the dispatch theorem.

For any C and K ≤ E the result has this precise form.

```lean
robustCapacity n k ε xs ≤ cap ↔
  ∀ ys, Nearby n ε xs ys → ∃ g, check n cap (route n k ys) g = true
```

The width is chosen once. The dispatch may adapt to the actual scores.
A different perturbation may be needed for each maximally loaded expert.
Neither averaging nor adding these componentwise maxima yields the
minimum common width in general.

## 4. Observations and exact outputs

[Combine.lean](../Moe/Combine.lean) derives `select_back`, a per-token
permutation theorem, from the global physical grid. `combine_eq` proves
that for every fixed integer contribution function of token and expert,
summing over the live physical jobs gives exactly the dense reference sum.
`stable_sum` covers score perturbations when the selected set is robust
and the contribution function stays fixed.

[Trace.lean](../Moe/Trace.lean) binds optional physical readings and claimed
outputs to the same trace. `readings_cell` specifies one live response.
`verify_iff` uses the logical dense sum to characterize the implementation's
physical sum check. `accept_exact` connects accepted recorded outputs to
that reference. `flags_iff` quantifies the set-stability guarantee over
all token rows.

## 5. Rechecking an exported theorem

[Cli/Proof.lean](../Cli/Proof.lean) prints decoded literals and instantiates
the theorems with kernel reduction. The proof does not read external files.
In particular, a checked file establishes facts about the literals it
contains. The input bytes, parsing, trace recording and user-supplied
weight tables remain separate trust boundaries. [tests/Audit.lean](../tests/Audit.lean)
visits the imported project modules, including private and generated
theorems, and only permits `propext`, `Classical.choice` and `Quot.sound`
as axiom dependencies. The suite also replays the built library and CLI
with `leanchecker`.

## 6. Expert parallelism

[Parallel.lean](../Moe/Parallel.lean) uses the [paired EP format](parallel.md).
Within `Moe.EP.Trace`, `segment_iff` and `expert_address` identify peer
membership and the global expert reconstructed from a local row.
`slot_exact` connects the worker grid to the original dispatch theorem.
`worker_cell` translates a rank and local row into the global expert ID.
It proves that a live origin names a selected expert at that position,
binds the observed value to the dense table and forces padding to have
no reading.

`transport_exact` exposes the two checked exchanges and the recorded
inverse lookup. `rankMajor_perm` proves the source and destination
buckets partition the indexed router jobs. `wire_perm` then pairs each
dispatch ID with its reverse payload and proves a permutation of the
indexed dense responses. `inverse_pair` identifies the exact pair read
at an inverse entry. `inverse_perm` uses uniqueness of IDs and the wire
length to show every physical position is read exactly once.

`restored_exact` derives the full ordered response list from these
wire pairs and inverse reads. The checker never compares this list
against the dense reference directly. It checks the captured gate
coefficients, response count and final scatter. `recovered_exact`
identifies the ordered job, gate and response triples. `restored_jobs`
and the grid permutation allow `total_eq` to transfer each token's
sum through the physical grid. `combined_exact` applies `combine_eq` to
conclude equality with single-process routing.

Each positive EP certificate instantiates the inverse, restored-value and
output results. Negative certificates prove rejection. Use the
[paired verifier](parallel.md#verify-a-paired-certificate) to bind
these results to the original byte streams and expected verdict.

## 7. Worker operands and two-layer experts

The [worker format](workers.md) carries source features, model parameters,
worker tensors and three int64 exchanges. [Worker.lean](../Moe/Worker.lean)
defines the integer MLP. `Worker.runs_exact` lifts the permutation of
received packets with offsets to a permutation of complete computations.
`Worker.back_exact` recovers the ordered tagged output after scatter.

In [Workers.lean](../Moe/Workers.lean), `Trace.incoming_perm` accounts for
every top-k assignment. `local_to_global` identifies the parameter shard
using rank, physical expert row and the division algorithm. `worker_exact`
then connects each receive offset to its return. `source_exact` derives
the reply sequence on each source from global conservation of tagged
replies and the source's observed IDs.

`slot_provenance` follows any live slot to one source token and top-k
position, including the actual features, expert weights, activation,
projection, both source buffers and restored value. `sound` yields the
single-process weighted sum, per-job restored values, inverse permutation
and permutation of complete runs. Its hypothesis checks the physical
scatter, never a supplied table of dense responses.

`redistribute` compares two accepted runs with the same k, scores, gates,
source features and global experts. The expert count follows from the
parameter list. Changing rank count, token ownership, local shard width,
slot order or padding preserves the restored values and final weighted sum.
