# Expert parallel trace v1

Run `moe --ep MODEL.json TRANSPORT.json`. A match exits 0. A mismatch
exits 1 with `valid:false` and a failing stage. Format, usage and I/O
errors exit 2. Prefix the arguments with `--emit-lean` to write Lean
source instead. Generation exits 0 for either verdict. Use the
[paired verifier](#verify-a-paired-certificate) to check a saved proof.

## Two files, one batch

The [model capture](../examples/ep.json) has 13 required fields. Indices
start at zero. Let T denote token count, R the number of ranks (at least
two), E the number of experts, K the number of experts selected per token
and J = T × K. R is the outer length of `slots`.

| Field | Meaning |
|---|---|
| `k`, `perRank`, `width` | K in 1..E, E/R experts per rank, padded slots per expert |
| `scores`, `gates`, `responses` | T × E integer tables for routing, coefficients and dense expert outputs |
| `sources` | Length T, each token's process rank |
| `slots` | R × perRank × width. A live entry is [global token, top-k position], padding is null |
| `observed` | Same shape and null mask, scalar output at each live slot |
| `inverse` | Length J, positions in the concatenated source buffers, listed in job ID order |
| `restored`, `weights` | Length J, unpermuted responses and actual coefficients in job ID order |
| `combined` | Length T, observed final scalar outputs |

Global expert e belongs to rank e / perRank and local row e % perRank.
Job ID t × K + p selects position p of token t after sorting scores
descending and breaking ties by smaller expert ID. The transport uses
these IDs as payload, with tokens and routing tables replicated at
workers. Within an expert row any permutation and padding placement work.

The [transport file](../examples/ep-transport.json) follows the
[lean-collectives](https://github.com/shencebebetterme/lean-collectives)
version 1 schema. Use group [0, …, R−1] with one rank record per member,
in order. Each rank records two int64 `all_to_all` events with one-dimensional
`input` and `output` buffers. `send` and `recv` count elements per peer.
The first event sends job IDs grouped by destination, ascending within
each destination. Receives concatenate sources in group order. The second
event returns scalar results in that same received order with reversed splits.
The inverse indexes the concatenation by source rank of the first inputs
paired with the second outputs. Both the job ID and the returned value must
match at each recorded inverse position.

For example, rank 0 sends IDs [0,1,3,2] in two blocks of lengths 3 and 1.
Rank 1 has a zero-length send to rank 0. In the
[counterexample](../examples/ep-transport-bad.json), both endpoints
swap 0 and 1 in the self-send on rank 0. Communication still agrees.
The IDs violate the specified dispatch order and the original inverse
would attach the wrong response to token 0's first choice. The EP checker
rejects at `transport`. A transfer-only check accepts both files.

The [equal-response batch](../examples/ep-equal.json) and the
[injected fault](../examples/ep-equal-bad.json) share the same
[wire](../examples/ep-equal-transport.json), the same eight responses of
2 and the same outputs `[-6,8,12,10]`. Rank 0 uses `[1,0,2,3]` instead of
`[0,1,2,3]` to gather its results. In the global inverse this exchanges
positions 2 and 3. Comparing only the final sums, or even every restored
scalar, misses this fault. The checker rejects at `inverse`. A swap of
indistinguishable payloads that preserves all recorded IDs and indices
cannot be detected from this schema.

## Verify a paired certificate

Build locally with `lake build`. For a negative example use the following
two commands.

```sh
.lake/build/bin/moe --emit-lean --ep examples/ep-equal-bad.json examples/ep-equal-transport.json > /tmp/EP.lean
python3 scripts/verify_ep.py examples/ep-equal-bad.json examples/ep-equal-transport.json /tmp/EP.lean --expect reject
```

For the corresponding positive proof change the model to
`examples/ep-equal.json` in both commands and specify `--expect accept`.
The verifier requires an explicit expected verdict.

| Verifier exit | Meaning |
|---|---|
| 0 | Both input files, the saved certificate and the expected verdict agree, and kernel replay succeeded |
| 1 | Original bytes, regenerated proof or expected verdict differ |
| 2 | Invalid invocation or input, exceeded limit, I/O error, timeout, build or kernel failure |

[verify_ep.py](../scripts/verify_ep.py) takes private snapshots of both
files. It checks the exact UTF-8 bytes encoded in two hex comment lines
and compares the entire certificate with freshly emitted source. An extra
newline in either JSON, a different valid proof, an edited verdict or an
appended Lean command invalidates the comparison. It checks the CLI's
verdict and exit code against the requested outcome. A second decoder
using Python's JSON library checks the fixed tags, renders the numeric
model and ranks independently, and adds Lean `rfl` checks for both
literals. It also checks the type of `Captured.verdict` against that
outcome. Only regenerated source and these fixed-form checks run in Lean.
The supplied proof is read as bytes and never executed.

This procedure trusts the local checkout, build, toolchain, byte comparison
and JSON decoders. The kernel proves the verdict on the typed records.
Hex comments preserve raw bytes for the external verifier. They do not
authenticate who collected the data. A bare theorem about literals alone
cannot establish which files were supplied. For the L5 replay contract,
retain both original files alongside the proof.

## Evidence and limits

[scripts/gloo.py](../scripts/gloo.py) uses two local PyTorch processes,
a file rendezvous and CPU Gloo. The sparse path reverses each local queue,
pads physical rows, evaluates scalar affine experts and scatters live
responses into receive order. After the reverse collective, each worker
records the inverse index tensor it actually used for gathering. The
assembler only adds the rank buffer offset and places entries in token
order. It never reconstructs a new inverse from the dispatch IDs.

A separate dense PyTorch calculation evaluates every expert before gathering.
It checks every restored value, gate and output. Fifteen good batches cover
K = 1..4, ties, signed coefficients, uneven splits and empty send or receive
buffers. The sixteenth batch corrupts the gather index before the operation
on one worker. All 16 pairs are checked and replayed in Lean. The original
first batch, its altered transport and the equal-response examples can be
reproduced on Linux with Python 3.13 and the pinned CPU packages.

```sh
lake build
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
PYTHON=.venv/bin/python scripts/check.sh --gloo
```

The model trusts the dense tables, source assignments and capture fidelity.
The certificate starts at typed numeric records. JSON parsing and checking
the fixed version, operation and dtype tags are external. Integer sums
and products are exact. Applying the result to machine arithmetic assumes
no overflow. The proof does not cover floating point, actual transport
execution, deadlock freedom, training, token dropping, replicated experts,
arbitrary wire orders or a particular production runtime.

Use plain decimal integers of at most 20 digits, unescaped keys, no extra
fields and at most 64 KiB per file. Buffers must fit signed int64.
Limits are 16 ranks, 64 experts, 128 tokens, 512 jobs and 2048 slots.
Replay additionally limits both files together to 16 KiB, four ranks,
64 cells per dense table and 128 slots per physical table. The same bounds
apply to malformed records. Each table may have up to 64 rows, each
one-dimensional data buffer up to 64 elements, each split vector up to
four entries. The verifier enforces a 90-second limit per subprocess.
