"""Replay fixed two-rank captures without needing PyTorch."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/moe"
VERIFY = ROOT / "scripts/verify_ep.py"
MODEL = ROOT / "examples/ep.json"
WIRE = ROOT / "examples/ep-transport.json"
BAD = ROOT / "examples/ep-transport-bad.json"
EQUAL = ROOT / "examples/ep-equal.json"
EQUAL_WIRE = ROOT / "examples/ep-equal-transport.json"
EQUAL_BAD = ROOT / "examples/ep-equal-bad.json"


def load(path):
    return json.loads(path.read_bytes())


def run(a, b, status, reason=None):
    p = subprocess.run([EXE, "--ep", a, b], capture_output=True, text=True)
    assert p.returncode == status, p
    if status == 2:
        assert p.stderr and not p.stdout
        return
    result = json.loads(p.stdout)
    if reason:
        assert result == {"valid": False, "error": reason}, result
    else:
        model = load(a)
        assert result == {"valid": True, "combined": model["combined"],
                          "jobs": len(model["scores"]) * model["k"], "world": len(model["slots"])}


def mutations(folder):
    a, b = folder / "model", folder / "wire"
    for path, value, reason in [
        (("sources", 0), 1, "transport"),
        (("sources", 0), 2, "shape"),
        (("perRank",), 3, "shape"),
        (("width",), 4, "slots"),
        (("slots", 0, 0, 1), [0, 1], "slots"),
        (("slots", 0, 0, 1), None, "slots"),
        (("slots", 1, 0, 0), [1, 0], "slots"),
        (("observed", 0, 0, 0), 0, "observed"),
        (("observed", 1, 0, 1), -4, "observed"),
        (("observed", 0, 1, 1), None, "observed"),
        (("inverse", 0), 1, "inverse"),
        (("inverse", 1), 800, "inverse"),
        (("restored", 0), 8, "inverse"),
        (("weights", 0), -2, "weights"),
        (("gates", 0, 0), 8, "weights"),
        (("combined", 0), 16, "combined"),
    ]:
        model = load(MODEL)
        obj = model
        for i in path[:-1]:
            obj = obj[i]
        obj[path[-1]] = value
        a.write_text(json.dumps(model))
        run(a, WIRE, 1, reason)
    for field in ["slots", "observed"]:
        # Same flattened rows, wrong number of local experts per worker.
        model = load(MODEL)
        model[field][0].append(model[field][1].pop(0))
        a.write_text(json.dumps(model))
        run(a, WIRE, 1, "shape")
    for event, key, value, status in [
        (0, "send", [2, 2], 1), (0, "recv", [0, 3], 1), (0, "send", [-1, 5], 2),
        (1, "output", [-8, -13, -6, -4], 1), (1, "input", [-8, -4, -13], 1),
        (0, "op", "all_reduce", 2), (1, "dtype", "int32", 2),
        (0, "extra", 0, 2), (1, "input", [2**63], 2), (1, "output", [-2**63-1], 2),
    ]:
        wire = load(WIRE)
        wire["ranks"][0]["events"][event][key] = value
        b.write_text(json.dumps(wire))
        run(MODEL, b, status, "transport")
    wire = load(WIRE)
    for change in [{"version": 2}, {"group": [1, 0]}, {"group": [0, 0]}]:
        b.write_text(json.dumps({**wire, **change}))
        run(MODEL, b, 2)
    for action in ("duplicate", "reverse", "order", "missing", "bothEnds"):
        wire = load(WIRE)
        r, s = wire["ranks"]
        if action == "duplicate":
            s["rank"] = r["rank"]
        elif action == "reverse":
            wire["ranks"].reverse()
        elif action == "order":
            s["events"].reverse()
        elif action == "missing":
            s["events"].pop()
        else:
            # Remote output at both endpoints, with matching splits.
            r["events"][1]["output"][3] = s["events"][1]["input"][0] = -5
        b.write_text(json.dumps(wire))
        run(MODEL, b, 2 if action == "missing" else 1, "transport")
    a.write_text(MODEL.read_text().replace('"k":2', '"k":2,"k":2'))
    run(a, WIRE, 2)
    b.write_text(WIRE.read_text().replace('"rank":0', '"rank":0,"rank":0'))
    run(MODEL, b, 2)


def equal_responses(folder):
    model, fault = load(EQUAL), load(EQUAL_BAD)
    assert model != fault and model == {**fault, "inverse": model["inverse"]}
    assert model["restored"] == [2] * 8 and model["combined"] == [-6, 8, 12, 10]
    run(EQUAL, EQUAL_WIRE, 0)
    run(EQUAL_BAD, EQUAL_WIRE, 1, "inverse")

    a = folder / "model"
    for change, reason in (
        ("reorder", None), ("local", "slots"), ("remote", "slots"),
        ("duplicate", "slots"), ("weights", "weights"), ("short", "inverse"),
    ):
        m = load(EQUAL)
        slots = m["slots"]
        if change == "reorder":
            # Move a hole and reverse live entries inside one worker row.
            for table in (slots, m["observed"]):
                table[0][0].reverse()
        elif change in ("local", "remote"):
            row = slots[0][1] if change == "local" else slots[1][0]
            row[1], slots[0][0][1] = slots[0][0][1], row[1]
        elif change == "duplicate":
            slots[0][0][2] = slots[0][0][1]
        elif change == "weights":
            # Same weighted sum for the same token, but different gate identities.
            m["weights"][:2] = reversed(m["weights"][:2])
        else:
            m["inverse"].pop()
            m["restored"].pop()
        a.write_text(json.dumps(m))
        run(a, EQUAL_WIRE, int(reason is not None), reason)


def verify(a, b, proof, expect, status=0, diagnostic=""):
    p = subprocess.run([sys.executable, VERIFY, a, b, proof, "--expect", expect],
                       capture_output=True, text=True)
    assert p.returncode == status, p
    if status:
        assert not p.stdout and diagnostic in p.stderr, p
    else:
        assert json.loads(p.stdout) == {"verified": True, "verdict": expect}


def emit(a, b):
    return subprocess.check_output([EXE, "--emit-lean", "--ep", a, b])


def replay(folder):
    proof = folder / "Proof.lean"
    for a, b, expect in [(MODEL, BAD, "reject"), (EQUAL_BAD, EQUAL_WIRE, "reject"),
                         (EQUAL, EQUAL_WIRE, "accept"), (MODEL, WIRE, "accept")]:
        doc = emit(a, b)
        proof.write_bytes(doc)
        verify(a, b, proof, expect)
        verify(a, b, proof, "accept" if expect == "reject" else "reject", 1, "verdict mismatch")
    assert b"theorem outputs" in doc and b"theorem inverse" in doc and b"theorem restored" in doc

    a, b = folder / "model", folder / "wire"
    a.write_bytes(MODEL.read_bytes() + b"\n")
    b.write_bytes(WIRE.read_bytes() + b"\n")
    verify(a, WIRE, proof, "accept", 1, "certificate mismatch: model bytes")
    verify(MODEL, b, proof, "accept", 1, "certificate mismatch: transport bytes")
    verify(MODEL, BAD, proof, "reject", 1, "certificate mismatch: transport bytes")

    # Same accepted outputs and same wire but a different, unused dense table cell.
    model = load(MODEL)
    model["gates"][0][3] += 1
    a.write_text(json.dumps(model))
    run(a, WIRE, 0)
    alternative = emit(a, WIRE)
    proof.write_bytes(alternative)
    verify(a, WIRE, proof, "accept")
    verify(MODEL, WIRE, proof, "accept", 1, "certificate mismatch: model bytes")
    # Splicing the original byte headers onto this valid proof must also fail.
    proof.write_bytes(b"\n".join(doc.split(b"\n")[:3] + alternative.split(b"\n")[3:]))
    verify(MODEL, WIRE, proof, "accept", 1, "certificate mismatch: regenerated proof")

    marker = folder / "executed"
    proof.write_bytes(doc + f'#eval IO.FS.writeFile "{marker}" "unsafe"\n'.encode())
    verify(MODEL, WIRE, proof, "accept", 1, "certificate mismatch: regenerated proof")
    assert not marker.exists()
    a.write_text("{")
    verify(a, WIRE, proof, "accept", 2)
    for key, value in [("weights", [1] * 65), ("observed", [[[None] * 129]]),
                       ("slots", [[[]] * 65]), ("responses", [[0] * 65])]:
        a.write_text(json.dumps({**load(MODEL), key: value}))
        p = subprocess.run([EXE, "--emit-lean", "--ep", a, WIRE], capture_output=True)
        assert p.returncode == 2 and not p.stdout and b"replay limit" in p.stderr, p

    # Exercise the kernel independently on a controlled edit to our own output.
    edit = doc.replace(b"inverse := [0, 1", b"inverse := [1, 0")
    assert edit != doc
    proof.write_bytes(edit)
    bad = subprocess.run(["lake", "env", "lean", "-DwarningAsError=true", proof],
                         capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0 and "is false" in bad.stdout, bad


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    assert load(MODEL)["combined"] == [-16, 18, -11, -18]
    run(MODEL, WIRE, 0)
    run(MODEL, BAD, 1, "transport")
    with tempfile.TemporaryDirectory() as tmp:
        mutations(Path(tmp))
        equal_responses(Path(tmp))
        replay(Path(tmp))
    print("EP traces, equal-response faults, byte bindings and kernel replays passed.")
