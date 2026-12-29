"""Offline worker regressions, including the exact silent error in the recorded run."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/workers.py"
GOOD = ROOT / "examples/workers.json"
ALT = ROOT / "examples/workers-alt.json"
MOVED = ROOT / "examples/extended/redistributed.json"
BAD = ROOT / "examples/workers-bad.json"
WRONG = ROOT / "examples/workers-output-bad.json"


def run(path, *args, status=0, fault=None):
    p = subprocess.run([sys.executable, "-S", CLI, path, *args], capture_output=True,
                       timeout=120, text=True)
    assert p.returncode == status, p
    if status == 2:
        assert not p.stdout and p.stderr, p
        if fault:
            assert fault in p.stderr, p
        return
    result = json.loads(p.stdout)
    assert not p.stderr and result["accepted"] == (status == 0) and result["error"] == fault, p
    assert result["input_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def capture(path):
    return json.loads(path.read_bytes())


def mutated(path, obj):
    path.write_text(json.dumps(obj))
    return path


def alter(data, address, replacement):
    obj = copy.deepcopy(data)
    part = obj
    for key in address[:-1]:
        part = part[key]
    part[address[-1]] = replacement
    return obj


def traffic(trace):
    """Check splits and payload words independently on every directed edge."""
    ranks = trace["transport"]["ranks"]
    for i, src in enumerate(ranks):
        for j, dst in enumerate(ranks):
            for send, recv in zip(src["events"], dst["events"], strict=True):
                a = sum(send["send"][:j])
                b = sum(recv["recv"][:i])
                n = send["send"][j]
                assert n == recv["recv"][i]
                assert send["input"][a:a+n] == recv["output"][b:b+n]


def cases(folder):
    issued = {}
    for path, fault, values in (
        (GOOD, None, [4, 97, -1, 180]),
        (ALT, None, [-136, 12, -8]),
        (MOVED, None, [4, 97, -1, 180]),
        (BAD, "worker_input", [4, 97, -1, 180]),
        (WRONG, "worker_output", [4, 97, 2, 180]),
    ):
        trace = capture(path)
        assert "responses" not in trace
        traffic(trace)
        proof = folder / (path.stem + ".lean")
        status = int(fault is not None)
        result = run(path, "--write", proof, status=status, fault=fault)
        assert run(path, "--verify", proof, status=status, fault=fault) == result
        assert result["combined"] == values and result["jobs"] == len(trace["restored"])
        assert result["proof_sha256"] == hashlib.sha256(proof.read_bytes()).hexdigest()
        if fault:
            a, b = (-2, -1) if path == BAD else (-11, -10)
            assert result["detail"] == dict(rank=1, localExpert=0, slot=1, component=0,
                                            job=5, offset=1, expected=a, observed=b)
            assert "theorem discrepancy" in proof.read_text()
        issued[path] = proof
    # Only a worker's first feature changed. ReLU masked the fault on both wires.
    assert alter(capture(GOOD), ("workers", 1, 0, "slots", 1, "features", 0), -1) == capture(BAD)
    assert capture(MOVED)["inverse"] != capture(GOOD)["inverse"]
    assert capture(WRONG)["restored"][5] == -10 and capture(GOOD)["restored"][5] == -11
    assert capture(ALT)["transport"]["ranks"][0]["events"][1]["output"] == []
    assert capture(ALT)["transport"]["ranks"][1]["events"][1]["input"] == []
    return issued


def binding(folder, proofs):
    file = folder / "relocated.json"
    file.write_bytes(GOOD.read_bytes())
    run(file, "--verify", proofs[GOOD])
    file.write_bytes(file.read_bytes() + b"\n")
    newline = folder / "ExtraLF.lean"
    run(file, "--write", newline)
    assert newline.read_bytes() != proofs[GOOD].read_bytes()
    for input_path, other in ((GOOD, proofs[ALT]), (ALT, proofs[GOOD]), (BAD, proofs[GOOD]),
                              (GOOD, proofs[BAD]), (WRONG, proofs[BAD]), (file, proofs[GOOD]),
                              (GOOD, newline)):
        run(input_path, "--verify", other, status=2, fault="certificate mismatch")
    file.write_bytes(b"{")
    run(file, "--verify", proofs[GOOD], status=2, fault="certificate mismatch")
    candidate = folder / "Untrusted.lean"
    marker = folder / "executed"
    good = proofs[GOOD].read_bytes()
    for contents in (good[:-1], good + f'#eval IO.FS.writeFile "{marker}" "unexpected"\n'.encode()):
        candidate.write_bytes(contents)
        run(GOOD, "--verify", candidate, status=2, fault="certificate mismatch")
        assert not marker.exists() and candidate.read_bytes() == contents


def typed_controls(folder, proofs):
    # These sources were just produced locally from the checked-in fixtures.
    # Do not pass a caller-supplied certificate to Lean.
    source = proofs[GOOD].read_text()
    for path, name in ((BAD, "Silent"), (WRONG, "Wrong"), (ALT, "Other"), (MOVED, "Moved")):
        generated = proofs[path].read_text().removeprefix("import Moe.Workers\n")
        source += generated.replace("WorkerReplay", name)
    source += """
namespace WorkerReplay
def changed := { sample with workers := sample.workers.modify 1 fun w =>
  { w with rows := w.rows.modify 0 fun row =>
    { row with slots := row.slots.modify 1 (Option.map fun c =>
      { c with features := c.features.modify 0 (· + 1) }) } } }

example : changed = Silent.sample := by decide +kernel
example : changed.verdict ≠ .ok := by decide +kernel
example : changed.wire = sample.wire ∧ changed.combined = sample.combined ∧
    changed.restored = sample.restored := by decide +kernel
example : ¬ changed.observed.Perm (changed.work.zipIdx.map changed.expected) := by decide +kernel
example : Wrong.sample.combined ≠ Wrong.sample.single := by decide +kernel
example : sample ≠ Other.sample := by decide +kernel
example : sample.world = 2 ∧ Moved.sample.world = 4 ∧ sample.inverse ≠ Moved.sample.inverse :=
  by decide +kernel
example : sample.combined = Moved.sample.combined ∧ sample.restored = Moved.sample.restored :=
  Moe.Workers.Trace.redistribute checked Moved.checked rfl rfl rfl rfl rfl
end WorkerReplay
"""
    control = folder / "Control.lean"
    control.write_text(source)
    subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true",
                    f"--root={folder}", control], cwd=ROOT, check=True, timeout=90)


def stages(path):
    data = capture(GOOD)
    events = ("transport", "ranks", 0, "events")
    first = ("workers", 0, 0, "slots", 1)
    for address, value, stage in (
        (("sources", 0), 2, "shape"),
        (events + (0, "output", 0), 3, "counts"),
        (events + (1, "recv"), [15, 10], "counts"),
        (events + (2, "send"), [6, 4], "counts"),
        (("features", 0, 0), 2, "dispatch"),
        (("workers", 1, 0, "layer", "shift"), 2, "worker_model"),
        (first + ("offset",), 1, "worker_input"),
        (first + ("job",), 1, "worker_input"),
        (first, None, "worker_input"),
        (first + ("hidden", 0), 7, "worker_hidden"),
        (events + (2, "input", 1), 3, "worker_scatter"),
        (events + (2, "output", 1), 3, "return_path"),
        (events + (2, "output"), [4, 32, 1, 2, 0, -3, 5, -11], "return_path"),
        (("inverse", 0), 20, "inverse"),
        (("restored", 0), 0, "inverse"),
        (("weights", 0), 1, "gate"),
        (("combined", 0), 5, "combine"),
    ):
        run(mutated(path, alter(data, address, value)), status=1, fault=stage)
    # Both endpoints agree on the wrong source feature, with unchanged counts.
    send = data["transport"]["ranks"][0]["events"][1]
    send["input"][2] = send["output"][2] = 2
    traffic(data)
    run(mutated(path, data), status=1, fault="dispatch")
    reordered = capture(GOOD)
    reordered["workers"][1][0]["slots"].reverse()
    run(mutated(path, reordered))


def malformed(path):
    data = capture(GOOD)
    events = ("transport", "ranks", 1, "events")
    for address, value in (
        (("version",), True),
        (("scores", 0, 0), 1.0),
        (("experts", 0, "up"), []),
        (("workers", 0, 0, "slots", 1, "value"), 2**63),
        (("features", 1), []),
        (("sources", 0), -1),
        (("gates", 0, 0), "0 }\n#eval 3"),
        (("transport", "group"), [1, 0]),
        (events + (0, "dtype"), "int32"),
        (events + (2, "op"), "all_reduce"),
        (events + (1, "output"), [0, 1, 2]),
        (("extra",), 5),
        (("width",), 10000),
    ):
        run(mutated(path, alter(data, address, value)), status=2)
    data["workers"][0][0]["layer"]["shift"] = data["experts"][0]["shift"] = 2**63 - 1
    run(mutated(path, data), status=2, fault="overflow")
    for raw in (b"{", b'{"k":2,' + GOOD.read_bytes()[1:], b" " * 65537, b"\xff"):
        path.write_bytes(raw)
        run(path, status=2)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        files = cases(folder)
        binding(folder, files)
        typed_controls(folder, files)
        stages(folder / "stage.json")
        malformed(folder / "malformed.json")
    print("Five worker captures, 12 rejection stages and a two-to-four rank comparison passed.")
