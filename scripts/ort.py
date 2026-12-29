"""A local ONNX CPU reference and independently grouped NumPy dispatch."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T, helper as h

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/moe"
HIDDEN = 6


def session(n: int, k: int, optimized: bool):
    info = h.make_tensor_value_info
    inputs = [
        info("hidden", T.FLOAT, [None, HIDDEN]),
        info("router", T.FLOAT, [HIDDEN, n]),
        info("experts", T.FLOAT, [HIDDEN, n]),
        info("bias", T.FLOAT, [n]),
        info("gate", T.INT64, [None, n]),
    ]
    outputs = [
        info("scores", T.FLOAT, [None, n]),
        info("ids", T.INT64, [None, k]),
        info("responses", T.INT64, [None, n]),
        info("y", T.INT64, [None]),
    ]
    nodes = [
        h.make_node("MatMul", ["hidden", "router"], ["scores"]),
        h.make_node("TopK", ["scores", "k"], ["kept", "ids"], axis=1, largest=1, sorted=1),
        h.make_node("MatMul", ["hidden", "experts"], ["raw"]),
        h.make_node("Add", ["raw", "bias"], ["shifted"]),
        h.make_node("Cast", ["shifted"], ["responses"], to=T.INT64),
        h.make_node("GatherElements", ["gate", "ids"], ["chosen_gates"], axis=1),
        h.make_node("GatherElements", ["responses", "ids"], ["chosen_values"], axis=1),
        h.make_node("Mul", ["chosen_gates", "chosen_values"], ["terms"]),
        h.make_node("ReduceSum", ["terms", "axis"], ["y"], keepdims=0),
    ]
    constants = [h.make_tensor("k", T.INT64, [1], [k]),
                 h.make_tensor("axis", T.INT64, [1], [1])]
    graph = h.make_graph(nodes, "integer-moe", inputs, outputs, constants)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL if optimized else
        ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    return ort.InferenceSession(model.SerializeToString(), sess_options=opts,
                                providers=["CPUExecutionProvider"])


def sample(rng, sessions, tokens, n, k):
    # Products and all possible partial sums are exactly representable in f32.
    x = rng.integers(-3, 4, (tokens, HIDDEN), dtype=np.int64)
    router = rng.integers(-2, 3, (HIDDEN, n), dtype=np.int64)
    w = rng.integers(-7, 8, (HIDDEN, n), dtype=np.int64)
    b = rng.integers(-10, 11, (n,), dtype=np.int64)
    gates = rng.integers(1, 8, (tokens, n), dtype=np.int64)
    x[0] = 0  # Force a complete tie that straddles the cutoff when k < n.
    args = {"hidden": x.astype("f"), "router": router.astype("f"),
            "experts": w.astype("f"), "bias": b.astype("f"), "gate": gates}
    scores, ids, responses, y = sessions[0].run(None, args)
    for original, optimized in zip((scores, ids, responses, y), sessions[1].run(None, args),
                                   strict=True):
        np.testing.assert_array_equal(original, optimized)
    exact = x @ router
    np.testing.assert_array_equal(scores, exact)
    np.testing.assert_array_equal(ids, np.argsort(-exact, axis=1, stable=True)[:, :k])
    np.testing.assert_array_equal(responses, x @ w + b)

    # Gather a physical batch for each expert, deliberately reverse local
    # order and leave a hole at slot 0. Do real work only on its live tokens.
    loads = np.bincount(ids.flatten(), minlength=n)
    cap = int(loads.max()) + 1
    packed = [[None] * cap for _ in range(n)]
    observed = [[None] * cap for _ in range(n)]
    sums = np.zeros(tokens, dtype=np.int64)
    for e in range(n):
        t, r = np.nonzero(ids == e)
        t, r = t[::-1], r[::-1]
        outputs = x[t] @ w[:, e] + b[e]
        np.add.at(sums, t, gates[t, e] * outputs)
        for slot in range(len(t)):
            packed[e][slot + 1] = [int(t[slot]), int(r[slot])]
            observed[e][slot + 1] = int(outputs[slot])
    np.testing.assert_array_equal(sums, y)
    trace = dict(mode="check", scores=exact.tolist(), gates=gates.tolist(),
                 responses=responses.tolist(), packed=packed, observed=observed,
                 k=k, capacity=cap, epsilon=1, combined=y.tolist())
    return trace, ids.tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, help="write the first fixture to a new JSON file")
    args = ap.parse_args()
    rng = np.random.default_rng(7023)
    requests = []
    for n, k in ((4, 2), (5, 1), (8, 4), (8, 8), (32, 4)):
        sessions = [session(n, k, opt) for opt in (False, True)]
        for tokens in [3, 1, 2, 4, 8, 16, 32, 64]:
            requests.append(sample(rng, sessions, tokens, n, k))
    payload = "".join(json.dumps(p) + "\n" for p, _ in requests)
    out = subprocess.run([EXE], input=payload, text=True, capture_output=True)
    if out.returncode:
        raise RuntimeError(out.stderr + out.stdout[:512])
    tokens = jobs = 0
    for (p, ids), line in zip(requests, out.stdout.splitlines(), strict=True):
        record = json.loads(line)
        assert record["valid"] and not record["canonical"]
        assert record["selected"] == ids and record["packed"] == p["packed"]
        assert record["observed"] == p["observed"]
        assert record["combined"] == p["combined"]
        tokens += len(ids)
        jobs += len(ids) * p["k"]
    print(f"ONNX Runtime {ort.__version__} CPU with optimizations off and on, NumPy "
          f"{np.__version__}, Lean: {len(requests)} traces, {tokens} tokens, {jobs} jobs.")
    if args.export:
        with args.export.open("x") as f:
            json.dump(requests[0][0], f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    main()
