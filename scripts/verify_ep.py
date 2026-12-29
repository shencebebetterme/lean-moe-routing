"""Bind a small EP certificate to two byte-for-byte inputs and an expected verdict."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / ".lake/build/bin/moe"


class Mismatch(Exception):
    pass


def number(x):
    if type(x) is not int:
        raise ValueError("expected integer")
    return str(x)


def array(xs, render=number):
    if type(xs) is not list:
        raise ValueError("expected array")
    return "[" + ", ".join(render(x) for x in xs) + "]"


def origin(x):
    if x is None:
        return "none"
    token, pos = x
    return f"some ({number(token)}, {number(pos)})"


def observation(x):
    return "none" if x is None else f"some ({number(x)})"


def record(fields):
    return "{ " + ", ".join(f"{k} := {v}" for k, v in fields.items()) + " }"


def model_literal(m):
    fields = {k: number(m[k]) for k in ("k", "width", "perRank")}
    for k in ("scores", "gates", "responses"):
        fields[k] = array(m[k], array)
    for k in ("sources", "inverse", "restored", "weights", "combined"):
        fields[k] = array(m[k])
    for k, cell in (("slots", origin), ("observed", observation)):
        fields[k] = array(m[k], lambda rows: array(rows, lambda row: array(row, cell)))
    if m.keys() != fields.keys():
        raise ValueError("unexpected model fields")
    return record(fields)


def event(e):
    if e["op"] != "all_to_all" or e["dtype"] != "int64" or len(e) != 6:
        raise ValueError("expected int64 all_to_all")
    return record({k: array(e[k]) for k in ("input", "output", "send", "recv")})


def rank(r):
    if len(r) != 2:
        raise ValueError("unexpected rank fields")
    forward, back = r["events"]
    return record(dict(rank=number(r["rank"]), dispatch=event(forward), back=event(back)))


def bindings(model, wire, accepted):
    """Reify the JSON independently using only fixed syntax and decimal integers."""
    m, w = json.loads(model), json.loads(wire)
    group = array(list(range(len(w["ranks"]))))
    if len(w) != 3 or number(w["version"]) != "1" or array(w["group"]) != group:
        raise ValueError("bad transport header")
    return f"""
set_option maxRecDepth 8192
example : Captured.trace = {model_literal(m)} := rfl
example : Captured.ranks = {array(w["ranks"], rank)} := rfl
example : Captured.trace.accept Captured.ranks = {str(accepted).lower()} := Captured.verdict
""".encode()


def command(args, statuses=(0,)):
    p = subprocess.run(args, cwd=ROOT, capture_output=True, timeout=90)
    if p.returncode not in statuses:
        detail = (p.stderr or p.stdout).decode(errors="replace").strip()
        raise ValueError(f"{Path(args[0]).name} exited {p.returncode}: {detail}")
    return p


def verify(args, tmp):
    # The checker, emitter, independent decoder and byte comparison use one snapshot.
    paths = []
    raw = []
    for kind in ("model", "transport"):
        with getattr(args, kind).open("rb") as f:
            data = f.read(16385)
        if len(data) > 16384:
            raise ValueError("EP replay limit exceeded")
        raw.append(data)
        paths.append(tmp / f"{kind}.json")
        paths[-1].write_bytes(data)

    fresh = command([EXE, "--emit-lean", "--ep", *paths]).stdout
    with args.certificate.open("rb") as f:
        supplied = f.read(len(fresh) + 1)
    for kind, data in zip(("model", "transport"), raw, strict=True):
        header = f"-- {kind}-utf8 {data.hex()}".encode()
        if header not in supplied.splitlines():
            raise Mismatch(f"certificate mismatch: {kind} bytes")
    if supplied != fresh:
        raise Mismatch("certificate mismatch: regenerated proof")

    expected = args.expect == "accept"
    checked = command([EXE, "--ep", *paths], statuses=(0, 1))
    if json.loads(checked.stdout)["valid"] is not (checked.returncode == 0):
        raise ValueError("inconsistent CLI status")
    if expected != (checked.returncode == 0):
        raise Mismatch(f"verdict mismatch: expected {args.expect}")

    # Never run the supplied path or contents. The independent literals must also
    # be definitionally equal to those in the locally regenerated proof.
    source = tmp / "Bound.lean"
    source.write_bytes(fresh + bindings(*raw, expected))
    replay = command(["lake", "env", "lean", "-DwarningAsError=true", source])
    if b"Captured.verdict" not in replay.stdout or b"sorryAx" in replay.stdout:
        raise ValueError("missing or incomplete kernel proof")
    print(json.dumps({"verified": True, "verdict": args.expect}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "transport", "certificate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expect", choices=["accept", "reject"], required=True)
    args = parser.parse_args()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            verify(args, Path(tmp))
    except Mismatch as e:
        print(e, file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
