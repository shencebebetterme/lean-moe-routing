"""Independent exact checks. Only the Python standard library is needed."""
from __future__ import annotations

import itertools
import json
import random
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/moe"


def run(cases, code=0):
    data = "".join((c if isinstance(c, str) else json.dumps(c)) + "\n" for c in cases)
    p = subprocess.run([EXE], input=data, text=True, capture_output=True, check=False)
    assert p.returncode == code, (p.returncode, p.stderr, p.stdout[:512])
    rows = list(map(json.loads, p.stdout.splitlines()))
    assert len(rows) == len(cases)
    return rows


def top(row, k):
    return sorted(range(len(row)), key=lambda i: (-row[i], i))[:k]


def canonical(s, k, cap):
    selected = [top(x, k) for x in s]
    buckets = [[] for _ in s[0]]
    for t, experts in enumerate(selected):
        for slot, e in enumerate(experts):
            buckets[e].append([t, slot])
    loads = list(map(len, buckets))
    return selected, loads, [b + [None] * (cap - len(b)) for b in buckets]


def arithmetic(p, packed):
    gates, resp = p["gates"], p["responses"]
    # A direct dense sum with no physical buffer indices.
    combined = [
        sum(gates[t][e] * resp[t][e] for e in top(scores, p["k"]))
        for t, scores in enumerate(p["scores"])
    ]
    observed = [
        [None if origin is None else resp[origin[0]][e] for origin in block]
        for e, block in enumerate(packed)
    ]
    return observed, combined


def compare(p, result):
    selected, loads, grid = canonical(p["scores"], p["k"], p["capacity"])
    assert result["selected"] == selected and result["loads"] == loads
    assert result["requiredCapacity"] == max(loads)
    assert result["robustCapacity"] == max(result["worstLoads"])
    assert result["robustFits"] == (max(result["worstLoads"]) <= p["capacity"])
    assert result["setStable"] == all(m["stable"] for m in result["margins"])
    assert result["valid"] == (max(loads) <= p["capacity"])
    if not result["valid"]:
        assert result["error"]["reason"] == "capacity" and result["packed"] is None
    else:
        expected = p.get("packed", grid)
        assert result["packed"] == expected
        assert result["canonical"] == (expected == grid)
        if "gates" in p:
            observed, combined = arithmetic(p, expected)
            assert result["observed"] == observed and result["combined"] == combined
    if not result["robustFits"]:
        w = result["stress"]
        for x, y in zip(p["scores"], w["scores"], strict=True):
            assert all(abs(a - b) <= p["epsilon"] for a, b in zip(x, y, strict=True))
        s2, loads2, _ = canonical(w["scores"], p["k"], p["capacity"])
        assert s2 == w["selected"]
        assert loads2[w["expert"]] == w["load"] == max(result["worstLoads"])
    else:
        assert "stress" not in result


def exact():
    # Test every short ternary row at every k. Enumerate its integer error
    # cube rather than assuming the extremal perturbation used in the proof.
    cases = []
    for n in range(1, 5):
        rows = list(itertools.product(range(-1, 2), repeat=n))
        for k in range(1, n + 1):
            for eps in range(3):
                cases.append(dict(k=k, scores=rows, capacity=len(rows), epsilon=eps))
    probes = 0
    boundaries = {}
    for p, out in zip(cases, run(cases), strict=True):
        compare(p, out)
        n, k, eps = out["experts"], p["k"], p["epsilon"]
        possible = Counter()
        for row, item in zip(p["scores"], out["margins"], strict=True):
            ref = frozenset(top(row, k))
            sets = set()
            for new in itertools.product(*(range(a - eps, a + eps + 1) for a in row)):
                sets.add(frozenset(top(new, k)))
                probes += 1
            possible.update(set().union(*sets))
            assert item["stable"] == (sets == {ref})
            if item["stable"]:
                assert "witness" not in item
            else:
                w = item["witness"]
                assert top(w["scores"], k) == w["selected"]
                assert frozenset(w["selected"]) != ref
                assert max(abs(a - b) for a, b in zip(w["scores"], row, strict=True)) <= eps
                boundaries.setdefault((row, k), eps)
            if k == n:
                assert "firstBreak" not in item
            elif eps == 2:
                assert item["firstBreak"] == boundaries[row, k]
        assert out["worstLoads"] == [possible[i] for i in range(n)]
    # Explicitly enumerate complete batches too, to catch accidental
    # summation of unrelated coordinatewise peaks.
    batch = [dict(k=1, scores=[row[:2], row[2:]], capacity=1, epsilon=1)
             for row in itertools.product(range(-1, 2), repeat=4)]
    for p, out in zip(batch, run(batch, 1), strict=True):
        compare(p, out)
        flat = sum(p["scores"], ())
        attainable = []
        for alt in itertools.product(*(range(a - 1, a + 2) for a in flat)):
            attainable.append(canonical([alt[:2], alt[2:]], 1, 1)[1])
        assert out["worstLoads"] == list(map(max, zip(*attainable)))
        assert out["robustCapacity"] == max(map(max, attainable))
    print(f"Checked {probes:,} perturbed score rows and {len(batch) * 81:,} complete batches.")


def shuffled():
    rng = random.Random(577)
    cases = []
    for _ in range(100):
        n, t = rng.randint(1, 10), rng.randint(1, 8)
        k, cap = rng.randint(1, n), t + rng.randint(0, 3)
        def matrix(size):
            return [[rng.randint(-size, size) for _ in range(n)] for _ in range(t)]
        s = matrix(6)
        args = dict(scores=s, k=k, capacity=cap, epsilon=rng.randint(0, 6),
                    gates=matrix(100), responses=matrix(10**28))
        _, _, grid = canonical(s, k, cap)
        for block in grid:
            rng.shuffle(block)
        observed, combined = arithmetic(args, grid)
        cases.extend([args, dict(args, mode="check", packed=grid,
                                 observed=observed, combined=combined)])
    for p, out in zip(cases, run(cases), strict=True):
        compare(p, out)
    print(f"Checked {len(cases)} weighted plans and reordered traces with exact integer products.")


def negatives():
    def source():
        return json.loads((ROOT / "examples/reordered.json").read_text())
    cases = []
    for key, index, bad, reason in [
        ("packed", (0, 1), [2, 0], "duplicateOrigin"),
        ("packed", (0, 2), None, "missingOrigin"),
        ("packed", (2, 1), [1, 0], "wrongExpert"),
        ("packed", (1, 2), [4, 0], "invalidOrigin"),
        ("packed", (1, 2), [1, 2], "invalidOrigin"),
        ("observed", (0, 0), -3, "workerReadings"),
        ("observed", (2, 2), 0, "workerReadings"),
        ("combined", (0,), 3, "combined"),
    ]:
        p = source()
        obj = p[key]
        for i in index[:-1]:
            obj = obj[i]
        obj[index[-1]] = bad
        cases.append((p, reason))
    p = source()
    # Exchange jobs in different experts. Both counts and all origins match.
    p["packed"][0][0], p["packed"][1][1] = p["packed"][1][1], p["packed"][0][0]
    cases.append((p, "wrongExpert"))
    cases.append((dict(source(), packed=[]), "shape"))
    cases.append((dict(source(), capacity=2), "capacity"))
    for (_, reason), output in zip(cases, run([p for p, _ in cases], 1), strict=True):
        assert not output["valid"] and output["error"]["reason"] == reason
        assert output["packed"] is None and "combined" not in output

    base = dict(scores=[[1, 2]], k=1, capacity=1)
    malformed = [
        {**base, **patch} for patch in [
            {"mode": "unexpected"}, {"mode": "check"}, {"mode": "plan", "packed": []},
            {"k": 3}, {"k": -1}, {"k": 0}, {"epsilon": -1}, {"epsilon": 2.5},
            {"gates": []}, {"combined": [1]}, {"capacity": -1}, {"capacity": 10**5},
            {"scores": []}, {"scores": [[]]}, {"scores": [[1], [2, 3]]},
            {"scores": [[True]]}, {"scores": [[3.0]]}, {"scores": [[10**99]]},
            {"packed": [[[-1, 0]]]}, {"packed": [[[0]]]}, {"packed": None},
            {"scores": [[1] * 129]}, {"scores": [[1]] * 257}, {"extra": 0},
            {"gates": [[1]], "responses": [[1, 2]]},
        ]
    ] + ['null', '{', '{"k":1,"scores":[[2]],"k":2,"capacity":1}',
         '{"k":1,"scores":[[1e5]],"capacity":1}']
    malformed.extend([
        dict(source(), observed=[[]] * 257),
        dict(source(), observed=[[None] * 16385]),
        dict(source(), combined=[1] * 257),
    ])
    mixed = [base, dict(base, capacity=0)] + malformed + [base]
    out = run(mixed, 2)
    assert out[0]["valid"] and out[-1]["valid"] and not out[1]["valid"]
    assert all(not e["valid"] and e["error"]["reason"] == "input" for e in out[2:-1])
    print(f"Rejected {len(cases)} invalid traces and {len(malformed)} malformed inputs.")


def replay():
    with tempfile.TemporaryDirectory() as tmp:
        proof = Path(tmp) / "Replay.lean"
        count = 0
        for path in sorted((ROOT / "examples").glob("*.json")):
            if path.name.startswith(("ep", "workers")):
                continue  # Parallel and worker fixtures have dedicated kernel replays.
            expected = 1 if path.stem == "duplicate" else 0
            p = subprocess.run([EXE, path], capture_output=True, text=True)
            assert p.returncode == expected
            doc = subprocess.check_output([EXE, "--emit-lean", path], text=True)
            proof.write_text(doc)
            lean = ["lake", "env", "lean", "-DwarningAsError=true", proof]
            out = subprocess.check_output(lean, text=True, cwd=ROOT)
            assert "sorryAx" not in out and "Captured.verdict" in out
            count += 1
            if path.stem == "tie":
                changed = doc.replace("scores : Matrix := [[2, 0]", "scores : Matrix := [[0, 2]")
                assert doc != changed
                proof.write_text(changed)
                bad = subprocess.run(lean, capture_output=True, text=True, cwd=ROOT)
                assert bad.returncode != 0 and "selected = [[0], [1]]\nis false" in bad.stdout, bad
        p = json.loads((ROOT / "examples/reordered.json").read_text())
        request = Path(tmp) / "Oversized.json"
        for claim in [{"observed": [[]] * 129}, {"observed": [[None] * 129]},
                      {"combined": [0] * 65}, {"packed": [[]] * 129},
                      {"packed": [[None] * 129]}, {"capacity": 129}]:
            request.write_text(json.dumps({**p, **claim}))
            large = subprocess.run([EXE, "--emit-lean", request], capture_output=True, text=True)
            assert large.returncode == 2 and not large.stdout and "limit" in large.stderr
        print(f"Replayed {count} certificates. The altered selection proof failed as expected.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    exact()
    shuffled()
    negatives()
    replay()
