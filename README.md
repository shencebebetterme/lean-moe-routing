# Lean MoE Routing

[中文](README.zh-CN.md) · [Trace format](docs/trace.md) · [Proof map](docs/proofs.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

Verify top-k routing, expert capacity, dispatch and weighted recombination in Lean 4. The checker follows token–expert pairs across Gloo ranks, including padding and permutations. For bounded integer score errors it computes the minimum safe uniform capacity or exhibits an overflowing batch.

[Replay a proof](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-moe-routing)

## Scope

Proofs start at integer scores and typed lists. The router has no token
dropping, capacity rerouting, grouped constraints or stochastic noise.
The perturbation budget bounds the score errors independently. Correlated
errors may require less capacity. The basic and paired EP formats take
dense expert outputs and gates. The worker format derives expert outputs
from source features and model parameters. Equal routing decisions ensure
an equal exact sum only when contributions remain fixed. Softmax,
floating-point accumulation, parsing, memory transfers, provider execution
and the provenance of captured bytes remain outside the proof. The
[proof map](docs/proofs.md) gives precise assumptions and theorem names.

## Two equal gaps, two different answers

Install Lean 4.35.0 with Elan. The project has no external Lean dependencies.

```sh
lake build
.lake/build/bin/moe examples/tie.json
```

Two tokens each select one of two experts. Higher scores win and the
smaller expert ID wins ties, matching [ONNX TopK](https://onnx.ai/onnx/operators/onnx__TopK.html)
with largest and sorted enabled.

| Token | Scores | Selected | First error budget that can flip the set |
|---:|---|---:|---:|
| 0 | [2, 0] | 0 | 2 |
| 1 | [0, 2] | 1 | 1 |

The original loads are `[1, 1]`, so a grid with one slot per expert works.
At error budget 1 the scores can become `[[3,-1],[1,1]]`. Both tokens now
select expert 0. The same run returns `valid=true`, `robustFits=false` and
`robustCapacity=2`. Its `stress` object records a witness that needs both slots.
[The theorem](Moe/RobustCapacity.lean) covers every permitted score change,
including simultaneous changes to all tokens and experts.

## Check a dispatch with padding

```sh
.lake/build/bin/moe examples/dispatch.json
.lake/build/bin/moe examples/reordered.json
.lake/build/bin/moe examples/duplicate.json  # expected exit 1
```

Rows belong to experts. Each live slot stores `[token, rank]` with zero-based
indices. The first two examples have identical exact outputs `[15,49,22]`
despite worker reordering and padding holes. The third gives expert 0 a
second copy of origin `[0,0]` and loses `[2,0]`. The counts stay `[2,3,1]`.
The checker rejects physical slot 2 of expert 0.

Provide a file, or stream one request per line on stdin. Exit 0 means
accepted, 1 means a rejected trace or insufficient current capacity, and
2 means a malformed request, I/O or usage error. A stream returns the
highest status. See [the format guide](docs/trace.md) for input fields,
limits, interpretation and a compact JSON example.

## Two ranks can agree on the wrong dispatch

Two CPU Gloo workers send eight job IDs and return scalar expert outputs.
With split vectors [3,1] and [0,4], the first command reports
`[-16,18,-11,-18]`. The second exits 1 after a swap of two IDs on both
ends of a transfer. A [communication check](https://github.com/shencebebetterme/lean-collectives)
alone accepts that exchange. Its order disagrees with the router.

```sh
.lake/build/bin/moe --ep examples/ep.json examples/ep-transport.json
.lake/build/bin/moe --ep examples/ep.json examples/ep-transport-bad.json
.lake/build/bin/moe --emit-lean --ep examples/ep.json examples/ep-transport.json > /tmp/EP.lean
python3 scripts/verify_ep.py examples/ep.json examples/ep-transport.json /tmp/EP.lean --expect accept
```

A second [Gloo capture](examples/ep-equal.json) returns 2 for every job.
Swapping two entries in rank 0's actual inverse leaves all wire values
and final outputs unchanged. The checker detects the wrong job IDs.

```sh
.lake/build/bin/moe --ep examples/ep-equal-bad.json examples/ep-equal-transport.json  # exit 1, inverse
```

[Reproduce the PyTorch comparisons](docs/parallel.md) with
`PYTHON=.venv/bin/python scripts/check.sh --gloo` after installing
[the CPU packages](requirements-torch.txt). The paired EP tests check 15
good batches and one injected inverse fault, then replay all 16 certificates.
Run `scripts/check.sh` for the offline regressions without PyTorch.

The [proof](Moe/Parallel.lean) establishes that each job occurs once on
the wire and that the recorded inverse is a permutation. It derives
the restored values from job IDs and return buffers, then proves equality
with the dense weighted sum. For small paired traces, the L5 verification
command above checks both original byte streams, the expected verdict
and independently decoded Lean literals. It replays locally generated
proofs only. Even a trailing newline changes the binding. See the
[verification contract](docs/parallel.md#verify-a-paired-certificate)
for exit codes and replay limits.

The model assumes trusted dense tables, faithful recording and no machine
overflow. The example sends job IDs with replicated inputs. The proof
does not verify the network, floating-point reductions or a production
runtime. Swapping identical scalar payloads without changing any recorded
ID or index is unobservable.

## A worker can read the wrong features and return the right answer

In this [two-rank Gloo run](examples/workers.json), rank 0 sends token 2
to global expert 2. Rank 1 receives job 5, gathers its three features into
slot 1 of local row 0 and computes a two-layer integer MLP. The first
hidden neuron sees −10. In the [faulty run](examples/workers-bad.json)
the first feature changes from −2 to −1 **after reception**. The neuron
now sees −9. ReLU maps both values to zero, so all three Gloo exchanges,
every restored scalar and the final outputs `[4,97,-1,180]` still agree.

```sh
lake build
out=$(mktemp -d)
python3 -S scripts/workers.py examples/workers.json --write "$out/Workers.lean"
python3 -S scripts/workers.py examples/workers.json --verify "$out/Workers.lean"
python3 -S scripts/workers.py examples/workers-bad.json         # exit 1, worker_input
python3 -S scripts/workers.py examples/workers-output-bad.json  # exit 1, worker_output
```

[Lean](Moe/Workers.lean) checks each gathered input, local parameter shard,
ReLU vector and scalar projection. It derives the match with a single-process
top-k weighted sum from tagged replies and the recorded inverse. The
[second fault](examples/workers-output-bad.json) reaches the reverse
exchange, changing token 2's total from −1 to 2. Both faulty runs pass
a communication-only check. The `redistribute` theorem also covers moving
the same model from two to four ranks and changing the source of every
token. The restored scalars and final sums stay fixed across both layouts.

This bounded L5 path uses Python 3.10+ and Lean. A valid proof of rejection
also exits 1. A stale proof, malformed record or replay failure exits 2.
See [worker captures](docs/workers.md) for the trust boundary, the
[empty-rank case](examples/workers-alt.json) and how to repeat 15 CPU
captures with two, three and four processes.

## Replay an input in the kernel

```sh
.lake/build/bin/moe --emit-lean examples/onnx.json > /tmp/MoeReplay.lean
lake env lean -DwarningAsError=true /tmp/MoeReplay.lean
```

The generated Lean file contains the decoded literals, current and worst
loads, stability flags, both capacity theorems and the dispatch verdict. For
an accepted trace it also proves exact recombination for **any** fixed
integer contribution per token and expert. A rejected trace gets a negative
proof. Always read the verdict and check the literals against the intended
input. The generator can emit a valid proof of rejection.

## Verify locally

```sh
scripts/check.sh
```

The default suite uses Lean and Python 3.10+. It audits theorem dependencies,
runs `leanchecker`, checks [concrete lemmas](tests/Examples.lean), compares
242,118 perturbed score rows and 6,561 complete batches with Python enumeration,
and checks 200 weighted plans and reordered traces. It rejects altered and
malformed inputs, replays all five example certificates and checks that an
edited score breaks the expected proof.

### ONNX Runtime CPU comparison

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-ort.txt
PYTHON=.venv/bin/python scripts/check.sh --ort
```

The optional [test](scripts/ort.py) constructs a small ONNX graph with a
six-feature linear router and biased scalar experts. It runs TopK,
GatherElements, integer gate multiplication and ReduceSum with CPU graph
optimizations off and on. NumPy groups tokens by expert, reverses local
order, inserts padding, evaluates the sparse batches, then scatters the
outputs. The Lean CLI checks each captured trace. In the pinned setup all
40 traces agreed across 650 tokens and 2,470 active jobs. The first
[fixture](examples/onnx.json) has selected IDs `[[0,1],[3,2],[3,1]]` and
combined outputs `[38,88,76]`. No model or dataset download is needed.
