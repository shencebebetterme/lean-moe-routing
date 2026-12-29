# Expert parallel trace v1

Run `moe --ep MODEL.json TRANSPORT.json`. A match exits 0. A mismatch
exits 1 with `valid:false` and a failing stage. Format, usage and I/O
errors exit 2. Prefix the arguments with `--emit-lean` to write Lean
source instead. Generation exits 0 for either verdict. Check
`Captured.verdict` and the literals, including rank order.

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
paired with the second outputs. This prevents ambiguous matches when two
experts return the same scalar.

For example, rank 0 sends IDs [0,1,3,2] in two blocks of lengths 3 and 1.
Rank 1 has a zero-length send to rank 0. In the
[counterexample](../examples/ep-transport-bad.json), both endpoints
swap 0 and 1 in the self-send on rank 0. Communication still agrees.
The IDs violate the specified dispatch order and the original inverse
would attach the wrong response to token 0's first choice. The EP checker
rejects at `transport`. A transfer-only check accepts both files.

## Evidence and limits

[scripts/gloo.py](../scripts/gloo.py) uses two local PyTorch processes,
a file rendezvous and CPU Gloo. The sparse path reverses each local queue,
evaluates scalar affine experts, scatters responses into receive order,
performs the reverse collective and applies the inverse and weights.
A separate dense PyTorch calculation evaluates every expert before gathering.
13 batches cover K = 1..4, ties, signed coefficients and uneven splits.
The checked-in first capture and one deliberately altered transport can
be reproduced on Linux with Python 3.13 and the pinned CPU packages.

```sh
lake build
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-torch.txt
GLOO_SOCKET_IFNAME=lo .venv/bin/python scripts/gloo.py --export .lake/ep
for file in examples/ep*.json; do cmp "$file" ".lake/ep/${file##*/}"; done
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
64 scores and 128 slots. Large proofs may require more Lean resources.
