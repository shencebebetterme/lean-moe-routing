# Using the dispatch checker

Run from the repository root after `lake build`.

```sh
echo '{"scores":[[2,0],[0,2]],"k":1,"capacity":1,"epsilon":1}' | .lake/build/bin/moe
```

## Input

A request contains one JSON object. All numbers are plain decimal integers.
All indices start at 0. Write T for the number of tokens, E for the number
of experts, K for the number of selected experts and C for the allocated
slots per expert.

| Field | Meaning |
|---|---|
| `scores` | Required rectangular T × E array of integer router scores. |
| `k` | K, from 1 through E. Highest scores come first. Lower expert IDs break ties. |
| `capacity` | C, any nonnegative integer within the slot limit. Zero is a valid allocation to test. |
| `epsilon` | Optional nonnegative error radius, default 0. Each score independently changes by an integer in [−ε, ε]. |
| `mode` | Optional `plan` or `check`. Defaults to `check` when `packed` is present, otherwise `plan`. |
| `packed` | Required for `check`, absent for `plan`. E rows of C slots. Each entry is `null` for padding or `[token, rank]`, with 0 ≤ rank < K. Expert ID equals the physical row number. |
| `gates`, `responses` | Optional pair of signed integer T × E matrices. Both tables must be present together. Values may be fixed-point ticks. The checker performs no rescaling. |
| `observed` | Optional in `check` with both dense tables. Physical E × C worker responses. Use `null` exactly at padding slots. |
| `combined` | Optional in `check` with both dense tables. One integer per token. Sum gate × response over its selected experts. |

Order within each expert row is arbitrary. A planner writes active origins
in increasing token and rank order, then pads. IDs are always checked,
even when two tokens have identical responses. The checker can also
validate a candidate with the correct routing and stale worker readings.

```json
{
  "mode": "check",
  "scores": [[2, 0], [0, 2]],
  "k": 1,
  "capacity": 2,
  "epsilon": 1,
  "gates": [[4, 3], [1, 0]],
  "responses": [[2, 6], [3, 7]],
  "packed": [[null, [0, 0]], [[1, 0], null]],
  "observed": [[null, 2], [7, null]],
  "combined": [8, 0]
}
```

Changing the second token's observed response from 7 to 6 leaves the
combined result unchanged because the selected gate is zero. The checker
still rejects the observation. Omitting `observed` checks only the
remaining claims.

## Output

- `valid` describes this allocation, trace and any supplied observations.
  `canonical` states whether an accepted grid matches planner order.
- `selected` records the K expert IDs per token in rank order.
  `loads` and `requiredCapacity` depend on the original scores.
- `worstLoads[e]` is the largest possible load of expert e.
  `robustCapacity` is their maximum. The vector of worst loads need
  not be jointly attainable. When `robustFits` is false, `stress` shows
  a batch whose peak exceeds C. A compiler or host must bind any real
  rounding error to the supplied ε before relying on this guarantee.
- `margins[t]` records whether every allowed perturbation preserves the
  selected ID set, possibly in a different order. When K < E, it includes
  the last selected ID `lastIn`, first excluded ID `firstOut`, score
  `gap` and smallest error budget `firstBreak` admitting a change.
  When the set can change, `witness` gives new scores and IDs. The
  batch-wide `setStable` flag is the conjunction of the row verdicts.
- Accepted requests return `packed` and, when given the dense tables,
  the expected `observed` and `combined` values. These are reference
  calculations even when no worker readings were submitted.
- Rejected requests have `packed=null`. The diagnostic `error.reason`
  is one of `capacity`, `shape`, `invalidOrigin`, `wrongExpert`,
  `duplicateOrigin`, `missingOrigin`, `workerReadings` or `combined`.
  An input or schema problem gives `input`. Diagnostics assist debugging
  and are outside the proof of the Boolean verdict.

## Limits and exit codes

Designed for small local inputs. Each record is at most 2 MiB. JSON keys
are unique, with no escapes, extra fields or nested objects. There are at
most 96 decimal digits per number, 256 tokens, 128 experts, 4,096
active slots and 16,384 physical slots. Even ill-shaped traces are limited
to 256 rows per physical table, 16,384 cells per physical table and 256
claimed token outputs. Integer results use Lean's `Int`,
so preserve all digits when decoding large JSON numbers downstream.

| Exit | Meaning |
|---:|---|
| 0 | All requests accepted, or a certificate was written to stdout. |
| 1 | At least one rejected request, with no parsing or I/O errors. |
| 2 | Malformed data, unreadable file, invalid CLI arguments or certificate too large. |

The CLI consumes one full JSON object when a path is provided, or one
object per nonblank input line otherwise. It continues a stream after an
invalid record. The optional `--emit-lean INPUT` form supports one file with
at most 64 score cells, 64 claimed outputs and 128 physical slots. Both
`packed` and `observed` are limited to 128 rows and 128 cells each. The
separate output mode lets a generated certificate prove a rejection.

## Reproduce a runtime observation

See the [optional environment](../README.md#onnx-runtime-cpu-comparison).
From the root, choose a new output path.

```sh
.venv/bin/python scripts/ort.py --export /tmp/trace-new.json
cmp /tmp/trace-new.json examples/onnx.json
.lake/build/bin/moe /tmp/trace-new.json
```

The ONNX graph evaluates all experts densely. NumPy evaluates the same
linear experts sparsely after explicit dispatch. Both paths use inputs
small enough for their floating-point intermediates to represent every
integer exactly. This comparison exercises the trace interface with
controlled data and makes no throughput claim.
