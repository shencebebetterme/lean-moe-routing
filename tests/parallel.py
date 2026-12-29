"""Replay fixed two-rank captures without needing PyTorch."""
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/moe"
MODEL = ROOT / "examples/ep.json"
WIRE = ROOT / "examples/ep-transport.json"
BAD = ROOT / "examples/ep-transport-bad.json"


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
        assert result == {"valid": True, "combined": [-16, 18, -11, -18], "jobs": 8, "world": 2}


def mutations(folder):
    a, b = folder / "model", folder / "wire"
    for path, value, reason in [
        (("sources", 0), 1, "transport"),
        (("perRank",), 3, "shape"),
        (("slots", 0, 0, 1), [0, 1], "slots"),
        (("slots", 1, 0, 0), [1, 0], "slots"),
        (("observed", 0, 0, 0), 0, "observed"),
        (("observed", 1, 0, 1), -4, "observed"),
        (("inverse", 0), 1, "inverse"),
        (("inverse", 1), 800, "inverse"),
        (("restored", 0), 8, "inverse"),
        (("weights", 0), -2, "weights"),
        (("gates", 0, 0), 8, "weights"),
        (("combined", 0), 16, "combined"),
    ]:
        model = json.loads(MODEL.read_text())
        obj = model
        for i in path[:-1]:
            obj = obj[i]
        obj[path[-1]] = value
        a.write_text(json.dumps(model))
        run(a, WIRE, 1, reason)
    for event, key, value, status in [
        (0, "send", [2, 2], 1), (0, "recv", [0, 3], 1),
        (1, "output", [-8, -13, -6, -4], 1), (1, "input", [-8, -4, -13], 1),
        (0, "op", "all_reduce", 2), (1, "dtype", "int32", 2),
        (0, "extra", 0, 2), (1, "input", [2**63], 2),
    ]:
        wire = json.loads(WIRE.read_text())
        wire["ranks"][0]["events"][event][key] = value
        b.write_text(json.dumps(wire))
        run(MODEL, b, status, "transport")
    a.write_text(MODEL.read_text().replace('"k":2', '"k":2,"k":2'))
    run(a, WIRE, 2)


def replay(folder):
    proof = folder / "Proof.lean"
    lean = ["lake", "env", "lean", "-DwarningAsError=true", proof]
    for path, expected in [(BAD, "false"), (WIRE, "true")]:
        doc = subprocess.check_output([EXE, "--emit-lean", "--ep", MODEL, path], text=True)
        assert f"trace.accept ranks = {expected}" in doc
        proof.write_text(doc)
        out = subprocess.check_output(lean, text=True, cwd=ROOT)
        assert "sorryAx" not in out and "Captured.verdict" in out
    assert "Captured.outputs" in out
    edit = doc.replace("inverse := [0, 1", "inverse := [1, 0")
    assert edit != doc
    proof.write_text(edit)
    bad = subprocess.run(lean, capture_output=True, text=True, cwd=ROOT)
    assert bad.returncode != 0 and "is false" in bad.stdout, bad


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    run(MODEL, WIRE, 0)
    run(MODEL, BAD, 1, "transport")
    with tempfile.TemporaryDirectory() as tmp:
        mutations(Path(tmp))
        replay(Path(tmp))
    print("EP fixtures, 21 mutations and positive, negative and tampered kernel replays passed.")
