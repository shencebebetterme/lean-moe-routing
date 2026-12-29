# From a Gloo packet to a worker MLP

[中文](workers.zh-CN.md) · [Proof map](proofs.md#7-worker-operands-and-two-layer-experts) · [Paired EP format](parallel.md)

The [worker capture](../examples/workers.json) carries the actual feature
vectors and both linear layers. A rank starts with only its source tokens
and expert shard. Every selected token–expert pair receives a job ID.
Three CPU Gloo calls exchange counts, packets and tagged responses.

## Replay offline

Build with Lean 4.35.0 and use Python 3.10+ with its standard library.

```sh
lake build
out=$(mktemp -d)
python3 -S scripts/workers.py examples/workers.json --write "$out/Good.lean"
python3 -S scripts/workers.py examples/workers.json --verify "$out/Good.lean"
python3 -S scripts/workers.py examples/workers-alt.json
```

The [CLI](../scripts/workers.py) validates the schema, predicts a verdict,
generates a closed Lean term from integer fields and checks it with
`lake env lean --trust=0`. Each successful replay prints JSON with the
verdict, observed outputs, dimensions and SHA-256 digests for the exact input
and proof bytes. The same procedure applies to faulty observations.

| Exit | Meaning |
|---:|---|
| 0 | The kernel proved acceptance and the semantic result. |
| 1 | The kernel proved the recorded failure stage and rejection. |
| 2 | Malformed input, exceeded bound, certificate mismatch, I/O or tool error. |

`--write` requires a fresh output path. `--verify` compares all supplied
bytes to the regenerated proof before running Lean on the regenerated
source in a private directory. A different valid recording, an appended
newline in the input or an extra Lean command in the proof gives
`certificate mismatch`. Relocating unchanged files works. Always inspect
the exit code since the proof file can establish rejection.

## What the silent fault changes

In the [accepted batch](../examples/workers.json), token 2 belongs to
source 0. Its top two experts are 1 and 2, with gate coefficients 1 and
3. Job 5 selects expert 2, local row 0 on rank 1. The worker reads
receive offset 1 into physical slot 1. The two-layer expert computes

```text
h = ReLU([[1, -3, 1], [0, 2, 1]] × x + [0, -1])
y = 4 × h[0] - 2 × h[1] + 1
```

| Actual run | Worker input x | h | Returned y | Token 2 total | Verdict |
|---|---|---|---:|---:|---|
| [Good](../examples/workers.json) | [−2, 3, 1] | [0, 6] | −11 | −1 | accept |
| [Input altered after gather](../examples/workers-bad.json) | [−1, 3, 1] | [0, 6] | −11 | −1 | worker_input |
| [Output incremented before scatter](../examples/workers-output-bad.json) | [−2, 3, 1] | [0, 6] | −10 | 2 | worker_output |

The first error is invisible to any check of the communication payloads
or final totals alone. The second one travels back through a valid exchange.
Expert 1 returns 32 in every run. The weighted sum is 32 + 3 × y.
The [alternate batch](../examples/workers-alt.json) changes expert weights,
feature and hidden widths and k. Rank 1 sends no jobs and rank 0 receives none.

## Input format

One UTF-8 JSON object, version 1, with zero-based indexing and signed int64
words. Counts and indices are nonnegative. Reject duplicate or extra keys,
fractional values, booleans and ragged arrays. The following are the
bounds of the offline replay. The Lean theorems are generic in the sizes.

| Field | Meaning and replay bounds |
|---|---|
| `version`, `k`, `perRank`, `width` | 1, number selected per token, local expert count M in 1..4, padded row width in 1..32 |
| `scores`, `gates` | T × E. Up to 8 tokens and 8 experts. E = R × M, 1 ≤ k ≤ E, T × k ≤ 24 |
| `sources`, `features` | T source ranks and T × D feature words. 1 ≤ D ≤ 8 |
| `experts` | E records with `up` (H × D), `bias` (H), `down` (H) and `shift` (one integer). 1 ≤ H ≤ 8 |
| `transport` | [lean-collectives v1](https://github.com/shencebebetterme/lean-collectives#trace-v1), ordered group 0..R−1, 2 ≤ R ≤ 4 |
| `workers` | R × M physical rows. Each holds the used `layer` and an array `slots` of the declared width. E × width ≤ 64 |
| `inverse`, `restored`, `weights` | T × k entries each, flattened in job order. The inverse indexes the rank-major concatenation of tagged return records |
| `combined` | T observed scalar outputs |

The input file is at most 64 KiB. Each event buffer holds at most 24 records.
Within a token, sort scores descending with smaller expert ID first on ties.
Job ID is token × k + selection position. A global expert e is on rank
⌊e/M⌋, local row e mod M. Send jobs grouped by destination, in job order
within a peer. Concatenate received segments in source order.

Every rank records three `all_to_all` events of dtype `int64`. The
`send` and `recv` splits count scalar words, including the ID words.

1. Exchange one job count with each peer.
2. Exchange records `[job, local row, feature 0, …, feature D−1]`.
3. Return records `[job, value]` at the corresponding receive offsets.

A live slot has `offset` in received records, `job`, `features`,
post-ReLU `hidden` and scalar `value`. A null slot is inactive. The
worker uses its padded feature tensor for both projections and scatters
only live rows. Each row can permute the slots and leave holes. The
[offline regressions](../tests/workers.py) also move holes and reverse
work without changing recorded offsets.

## What is proved

The [worker lemmas](../Moe/Worker.lean) derive the ordered return buffer
from a permutation of the received packets with offsets, the two model
stages and the inverse scatter. [Trace.slot_provenance](../Moe/Workers.lean)
links any live slot to the selected global expert, source token, source
buffers, model parameters, feature vector, activation, projected value
and restored scalar.

`WorkerReplay.checked` proves the verdict on the typed capture.
`WorkerReplay.result` applies `Moe.Workers.Trace.sound`. It gives equality
of the final vector to the single-process top-k weighted sum, per-job
response equality, a permutation of the inverse positions and a permutation
of complete worker computations. The checker uses the recorded restored
scalars for its final scatter. No dense response table is an input.
`WorkerReplay.provenance` and `WorkerReplay.reverseOrder` give per-slot
and per-source results. A rejection has `failure` and `rejected`.
For a numerical worker-input, activation or projection mismatch the JSON
`detail` gives a physical coordinate, job, receive offset and the two values.
The generated `discrepancy` theorem verifies that particular difference.

The first failing stage is one of `shape`, `counts`, `dispatch`,
`worker_model`, `worker_input`, `worker_hidden`, `worker_output`,
`worker_scatter`, `return_path`, `inverse`, `gate` and `combine`.

The proof assumes the source features, scores, gates, assigned ranks and
global model describe the intended computation. Trust the recorder, decoding,
file binding and local tools. SHA-256 binds bytes without authenticating their
origin. The kernel works over unbounded integers. For active dot products and
weighted sums the Python adapter conservatively requires the sum of absolute
products plus absolute bias to fit signed int64. Applying the model still
assumes faithful machine execution. This path excludes floating point, router
or softmax generation, dropping, replication of experts, training, discarded
padding values, network liveness and correctness of PyTorch itself.

## Repeat the comparison

```sh
lake build
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
out=$(mktemp -d)
GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python scripts/capture_workers.py --export "$out"
for f in examples/workers*.json; do cmp "$f" "$out/${f##*/}"; done
PYTHON=.venv/bin/python scripts/check.sh --gloo
```

The [producer](../scripts/capture_workers.py) uses PyTorch 2.10.0+cpu,
NumPy 2.4.3, a local file rendezvous and loopback Gloo. Its default run
recreates the four two-rank observations. The suite adds `--extended`
for ten valid captures and five injected faults in total. The extra faults
change a dispatched feature, use a stale local bias and swap two scatter
positions. Three- and four-rank cases each cover 24 jobs. The largest has
eight experts and 8 × 8 input projections. Every valid run agrees with a
separate dense PyTorch contraction, and all 15 verdicts replay in Lean.

The extended run also exports [redistributed.json](../examples/extended/redistributed.json). It moves the original
four experts from two ranks to four, one per rank, changes every token's
source and pads each row to six slots. The producer applies
`Moe.Workers.Trace.redistribute` to the two freshly issued proofs. The
kernel derives the same restored values and final outputs, using only equal
k, scores, gates, features and global expert parameters as the shared inputs.
Pass `--extended` directly to the producer to keep this fifth trace.

With a built sibling checkout of lean-collectives, check the return fault's
three communication events independently.

```sh
out=$(mktemp -d)
python3 -c 'import json; print(json.dumps(json.load(open("examples/workers-output-bad.json"))["transport"]))' > "$out/wire.json"
../lean-collectives/.lake/build/bin/collectives "$out/wire.json"
```

This returns `"valid":true` for all three rounds. The worker checker exits 1
on the same observation.
