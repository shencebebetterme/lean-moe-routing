"""Issue or replay a kernel proof about a bounded integer expert-parallel capture."""
import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MAX_INPUT = 64 * 1024
MAX_JOBS = 24
MAX_INT = 2**63 - 1


def require(test, message):
    if not test:
        raise ValueError(message)


def obj(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def fields(data, names):
    require(type(data) is dict and data.keys() == set(names.split()), f"expected fields {names}")


def integer(x, *, unsigned=False):
    require(type(x) is int and (0 if unsigned else -MAX_INT - 1) <= x <= MAX_INT, "expected int64")
    return x


def size(x, limit):
    require(1 <= integer(x) <= limit, f"expected size 1..{limit}")
    return x


def array(xs, n):
    require(type(xs) is list and len(xs) == n, f"expected array of length {n}")
    return xs


def vector(xs, n, *, unsigned=False):
    return [integer(x, unsigned=unsigned) for x in array(xs, n)]


def matrix(xs, n, m):
    return [vector(row, m) for row in array(xs, n)]


def layer(e, d, h):
    fields(e, "up bias down shift")
    return dict(up=matrix(e["up"], h, d), bias=vector(e["bias"], h),
                down=vector(e["down"], h), shift=integer(e["shift"]))


def cell(x, d, h):
    if x is None:
        return None
    fields(x, "offset job features hidden value")
    return dict(offset=integer(x["offset"], unsigned=True), job=integer(x["job"], unsigned=True),
                features=vector(x["features"], d), hidden=vector(x["hidden"], h),
                value=integer(x["value"]))


def row(x, width, d, h):
    fields(x, "layer slots")
    return dict(layer=layer(x["layer"], d, h),
                slots=[cell(c, d, h) for c in array(x["slots"], width)])


def event(e, ranks, width):
    """Convert fixed-width int64 words to counts, packets or tagged replies."""
    fields(e, "op dtype input output send recv")
    require(e["op"] == "all_to_all" and e["dtype"] == "int64", "expected int64 all_to_all")

    def decode(xs):
        require(type(xs) is list and len(xs) % width == 0 and
                len(xs) <= MAX_JOBS * width, "invalid wire buffer")
        if width == 1:
            return vector(xs, ranks, unsigned=True)
        rows = []
        for i in range(0, len(xs), width):
            job = integer(xs[i], unsigned=True)
            if width == 2:
                rows.append((job, integer(xs[i + 1])))
            else:
                rows.append(dict(job=job, row=integer(xs[i + 1], unsigned=True),
                                 features=vector(xs[i + 2:i + width], width - 2)))
        return rows

    return dict(input=decode(e["input"]), output=decode(e["output"]),
                send=vector(e["send"], ranks, unsigned=True), recv=vector(e["recv"], ranks, unsigned=True))


def decode(raw):
    """Validate all keys and types before constructing the fixed Lean literal vocabulary."""
    a = json.loads(raw.decode("utf-8"), object_pairs_hook=obj)
    fields(a, "version k perRank width scores sources gates features experts transport workers "
              "inverse restored weights combined")
    wire = a["transport"]
    fields(wire, "version group ranks")
    require(integer(a["version"]) == integer(wire["version"]) == 1, "expected version 1")
    ranks = size(len(wire["ranks"]), 4)
    require(ranks >= 2 and vector(wire["group"], ranks) == list(range(ranks)), "invalid group")
    n = size(len(a["scores"]), 8)
    m = size(a["perRank"], 4)
    e = size(m * ranks, 8)
    k, width = size(a["k"], e), size(a["width"], 32)
    jobs = size(k * n, MAX_JOBS)
    require(e * width <= 64, "too many physical slots")
    d = size(len(a["features"][0]), 8)
    h = size(len(a["experts"][0]["bias"]), 8)
    workers = []
    for part, rows in zip(array(wire["ranks"], ranks), array(a["workers"], ranks), strict=True):
        fields(part, "rank events")
        counts, dispatch, back = array(part["events"], 3)
        workers.append(dict(rank=integer(part["rank"], unsigned=True),
                            counts=event(counts, ranks, 1), dispatch=event(dispatch, ranks, d + 2),
                            back=event(back, ranks, 2),
                            rows=[row(x, width, d, h) for x in array(rows, m)]))
    return dict(k=k, perRank=m, width=width, scores=matrix(a["scores"], n, e),
                sources=vector(a["sources"], n, unsigned=True), gates=matrix(a["gates"], n, e),
                features=matrix(a["features"], n, d),
                experts=[layer(x, d, h) for x in array(a["experts"], e)], workers=workers,
                inverse=vector(a["inverse"], jobs, unsigned=True),
                restored=vector(a["restored"], jobs), weights=vector(a["weights"], jobs),
                combined=vector(a["combined"], n))


def dot(xs, ys, bias=0):
    terms = [a * b for a, b in zip(xs, ys, strict=True)]
    # A sufficient bound independent of the order used by the CPU reduction.
    require(sum(map(abs, terms)) + abs(bias) <= MAX_INT, "possible signed int64 overflow")
    return sum(terms, bias)


def activate(e, features):
    return [max(0, dot(up, features, b)) for up, b in zip(e["up"], e["bias"], strict=True)]


def diagnose(t):
    """Predict the first failing stage independently. The kernel checks this prediction."""
    workers, m, k = t["workers"], t["perRank"], t["k"]
    ranks = range(len(workers))
    if any(r not in ranks for r in t["sources"]):
        return "shape"
    selected = [e for scores in t["scores"]
                for e in sorted(range(len(scores)), key=lambda e: (-scores[e], e))[:k]]
    parts = [[[] for _ in ranks] for _ in ranks]
    for job, expert in enumerate(selected):
        token = job // k
        parts[t["sources"][token]][expert // m].append(
            dict(job=job, row=expert % m, features=t["features"][token]))
    packet_size = len(t["features"][0]) + 2
    for r, w in enumerate(workers):
        send = list(map(len, parts[r]))
        recv = [len(row[r]) for row in parts]
        ones = [1 for _ in ranks]
        if (w["rank"] != r or w["counts"] != dict(input=send, output=recv, send=ones, recv=ones)
                or w["dispatch"]["send"] != [n * packet_size for n in send]
                or w["dispatch"]["recv"] != [n * packet_size for n in recv]
                or w["back"]["send"] != [n * 2 for n in recv]
                or w["back"]["recv"] != [n * 2 for n in send]):
            return "counts"
    for r, w in enumerate(workers):
        if (w["dispatch"]["input"] != [p for peer in parts[r] for p in peer]
                or w["dispatch"]["output"] != [p for peer in parts for p in peer[r]]):
            return "dispatch"
    for r, w in enumerate(workers):
        if [x["layer"] for x in w["rows"]] != t["experts"][r*m:(r+1)*m]:
            return "worker_model"
    batches = [[(i, row["layer"], c) for i, row in enumerate(w["rows"])
                for c in row["slots"] if c is not None] for w in workers]
    for w, batch in zip(workers, batches, strict=True):
        seen = sorted((c["offset"], c["job"], i, c["features"]) for i, _, c in batch)
        expected = [(i, p["job"], p["row"], p["features"])
                    for i, p in enumerate(w["dispatch"]["output"])]
        if seen != expected:
            return "worker_input"
    for batch in batches:
        for _, e, c in batch:
            if c["hidden"] != activate(e, c["features"]):
                return "worker_hidden"
    for batch in batches:
        for _, e, c in batch:
            if c["value"] != dot(e["down"], c["hidden"], e["shift"]):
                return "worker_output"
    for w, batch in zip(workers, batches, strict=True):
        seen = sorted((c["offset"], (c["job"], c["value"])) for _, _, c in batch)
        if seen != list(enumerate(w["back"]["input"])):
            return "worker_scatter"
    wire = [reply for w in workers for reply in w["back"]["output"]]
    if Counter(wire) != Counter(reply for w in workers for reply in w["back"]["input"]):
        return "return_path"
    for w in workers:
        if [i for i, _ in w["back"]["output"]] != [p["job"] for p in w["dispatch"]["input"]]:
            return "return_path"
    for i, (p, v) in enumerate(zip(t["inverse"], t["restored"], strict=True)):
        if p >= len(wire) or wire[p] != (i, v):
            return "inverse"
    if t["weights"] != [t["gates"][i // k][e] for i, e in enumerate(selected)]:
        return "gate"
    combined = [dot(t["weights"][i:i+k], t["restored"][i:i+k]) for i in range(0, len(selected), k)]
    return None if t["combined"] == combined else "combine"


def discrepancy(t, error):
    """Look for a concrete coordinate whose expected and recorded words differ."""
    if error not in ("worker_input", "worker_hidden", "worker_output"):
        return None
    for r, w in enumerate(t["workers"]):
        for i, row in enumerate(w["rows"]):
            e = row["layer"]
            for slot, c in enumerate(row["slots"]):
                if c is None:
                    continue
                if error == "worker_input":
                    received = w["dispatch"]["output"]
                    if c["offset"] >= len(received):
                        continue
                    p = received[c["offset"]]
                    if (c["job"], i) != (p["job"], p["row"]):
                        continue
                    wanted, seen = p["features"], c["features"]
                elif error == "worker_hidden":
                    wanted, seen = activate(e, c["features"]), c["hidden"]
                else:
                    wanted, seen = [dot(e["down"], c["hidden"], e["shift"])], [c["value"]]
                for j, (a, b) in enumerate(zip(wanted, seen, strict=True)):
                    if a != b:
                        return dict(rank=r, localExpert=i, slot=slot, component=j,
                                    job=c["job"], offset=c["offset"], expected=a, observed=b)
    return None


def literal(x, indent=4):
    """Only integers, fixed field names and closed constructors reach Lean."""
    if x is None:
        return "none"
    if type(x) is int:
        return str(x)

    def block(left, items, right):
        gap = "\n" + " " * indent
        return left + gap + "  " + ("," + gap + "  ").join(items) + gap + right

    if type(x) is list:
        if any(type(v) is dict for v in x):
            return block("[", (literal(v, indent + 2) for v in x), "]")
        return "[" + ", ".join(map(literal, x)) + "]"
    if type(x) is tuple:
        return "(" + ", ".join(map(literal, x)) + ")"
    if type(x) is dict:
        if "rank" in x or "slots" in x or "send" in x:
            return block("{", (f"{k} := {literal(v, indent + 2)}" for k, v in x.items()), "}")
        name = "some " if "offset" in x else ""
        return name + "{ " + ", ".join(f"{key} := {literal(v)}" for key, v in x.items()) + " }"
    raise ValueError("invalid literal")


def header(digest):
    return f"import Moe.Workers\n-- input-sha256 {digest}\n".encode("ascii")


def proof(t, digest, error, detail):
    fields = ",\n    ".join(f"{key} := {literal(v)}" for key, v in t.items())
    start = f"""set_option maxRecDepth 32768
set_option maxHeartbeats 30000000

namespace WorkerReplay
def sample : Moe.Workers.Trace :=
  {{ {fields} }}

"""
    if error:
        body = f"""theorem failure : sample.verdict = .{error} := by decide +kernel
theorem rejected : sample.verdict ≠ .ok := by rw [failure]; decide +kernel
"""
        if detail is not None:
            at = " ".join(str(detail[k]) for k in ("rank", "localExpert", "slot", "component"))
            words = tuple(detail[k] for k in ("job", "offset", "expected", "observed"))
            body += f"""
theorem discrepancy :
    sample.discrepancy sample.verdict {at} = some {literal(words)} := by
  rw [failure]
  decide +kernel
"""
    else:
        body = """theorem checked : sample.verdict = .ok := by decide +kernel

theorem result :
    sample.combined = sample.single ∧
    sample.restored = sample.work.map sample.response ∧
    sample.inverse.Perm (List.range sample.wire.length) ∧
    sample.observed.Perm (sample.work.zipIdx.map sample.expected) :=
  Moe.Workers.Trace.sound checked

theorem reverseOrder (r : Nat) (hr : r ∈ sample.peers) :
    (sample.worker r).back.output = (sample.outgoing r).map fun a => (a.2, sample.response a.1) :=
  Moe.Workers.Trace.source_exact (Moe.Workers.Trace.valid checked) hr

theorem provenance (r i : Nat) (hr : r ∈ sample.peers) (x : Moe.Workers.Run)
    (hx : (x, i) ∈ (sample.worker r).runs) : sample.Linked r i x :=
  Moe.Workers.Trace.slot_provenance (Moe.Workers.Trace.valid checked) hr hx
"""
    return header(digest) + (start + body + "end WorkerReplay\n").encode("utf-8")


def replay(fresh):
    # Only this process's freshly rendered, closed literal and proof are compiled.
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "Replay.lean"
        source.write_bytes(fresh)
        run = subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true",
                              f"--root={directory}", source], cwd=ROOT, capture_output=True, timeout=90)
        require(run.returncode == 0, "kernel replay failed: " +
                (run.stdout + run.stderr)[:1600].decode(errors="replace"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, help="create a fresh proof file after replay")
    mode.add_argument("--verify", type=Path, help="require exact certificate bytes and replay locally")
    args = parser.parse_args()
    try:
        with args.capture.open("rb") as source:
            raw = source.read(MAX_INPUT + 1)
        digest = hashlib.sha256(raw).hexdigest()
        with args.verify.open("rb") if args.verify else nullcontext() as candidate:
            # Give stale proofs the same diagnosis even when the new input cannot be parsed.
            if candidate is not None:
                prefix = candidate.read(len(header(digest)))
                require(prefix == header(digest), "certificate mismatch")
            require(len(raw) <= MAX_INPUT, "input exceeds 64 KiB")
            t = decode(raw)
            error = diagnose(t)
            detail = discrepancy(t, error)
            fresh = proof(t, digest, error, detail)
            if candidate is not None:
                require(prefix + candidate.read(len(fresh) + 1) == fresh, "certificate mismatch")
        replay(fresh)
        if args.write:
            with args.write.open("xb") as out:
                out.write(fresh)
        result = dict(accepted=error is None, error=error, ranks=len(t["workers"]),
                      experts=len(t["experts"]), tokens=len(t["features"]),
                      features=len(t["features"][0]), hidden=len(t["experts"][0]["bias"]),
                      topK=t["k"], jobs=len(t["restored"]), combined=t["combined"],
                      restored=t["restored"], input_sha256=digest,
                      proof_sha256=hashlib.sha256(fresh).hexdigest())
        if detail is not None:
            result["detail"] = detail
        print(json.dumps(result))
        return int(error is not None)
    except (ValueError, TypeError, IndexError, KeyError, RecursionError, OSError,
            subprocess.TimeoutExpired) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
