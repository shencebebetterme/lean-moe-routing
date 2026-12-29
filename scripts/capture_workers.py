"""Capture source-only tokens, worker-local MLPs and all three real CPU Gloo calls."""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PER_RANK = 2
PUBLISHED = (
    ("workers", 0, None),
    ("workers-alt", 1, None),
    ("workers-bad", 0, "worker_input"),
    ("workers-output-bad", 0, "worker_output"),
)
EXTRA = tuple((f"random-{i}", i, None) for i in range(2, 7)) + (
    ("stale", 0, "worker_model"),
    ("dispatch", 0, "dispatch"),
    ("scatter", 0, "worker_scatter"),
)


def save(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def model(index, world):
    """Fixed tiny probes. The second has an empty source and an empty receiver."""
    if index == "redistributed":
        # Same router and experts, but one local expert per rank and new token owners.
        return {**model(0, 2), "perRank": 1, "width": 6, "sources": [3, 0, 2, 1]}
    generator = torch.Generator().manual_seed(1951 + index)

    def numbers(*shape):
        return torch.randint(-4, 5, shape, generator=generator).tolist()

    if index == 0:
        scores = [[6, 2, 8, 1], [8, 8, 2, 3], [5, 9, 7, 1], [4, 5, 1, 8]]
        sources = [0, 1, 0, 1]
        features = [[1, 2, -1], [2, -3, 1], [-2, 3, 1], [-1, 4, 2]]
        k, hidden = 2, 2
    elif index == 1:
        scores = [[-1, 1, 9, 8], [0, 0, 8, 9], [1, 0, 7, 7]]
        sources = [0, 0, 0]
        features = [[-1, 3], [0, 2], [2, -3]]
        k, hidden = 1, 3
    elif world > 2:
        # Test the full 24-job bound, including the largest input and hidden widths.
        n, k, hidden = (4, 6, 4) if world == 3 else (3, 8, 8)
        scores = numbers(n, world * PER_RANK)
        sources = [1, 2, 0, 2] if world == 3 else [3, 2, 1]
        features = numbers(n, hidden)
    else:
        n = 2 + index % 3
        scores = numbers(n, world * PER_RANK)
        sources = torch.randint(0, world, (n,), generator=generator).tolist()
        features = numbers(n, 1 + index % 4)
        k, hidden = index % 4 + 1, 1 + index % 3
    gates = numbers(len(scores), PER_RANK * world)
    experts = [dict(up=numbers(hidden, len(features[0])), bias=numbers(hidden),
                    down=numbers(hidden), shift=numbers(1)[0]) for _ in range(PER_RANK * world)]
    if index == 0:
        gates[2][2] = 3
        # Changing token 2's first component by one leaves the first neuron inactive.
        experts[2] = dict(up=[[1, -3, 1], [0, 2, 1]], bias=[0, -1], down=[4, -2], shift=1)
    return dict(version=1, k=k, perRank=PER_RANK, width=len(scores) + 1,
                scores=scores, sources=sources, gates=gates, features=features, experts=experts)


def shard(data, rank):
    # Each subprocess gets just its source rows and its own expert parameters.
    indices = [i for i, r in enumerate(data["sources"]) if r == rank]
    m = data["perRank"]
    tables = {k: [data[k][i] for i in indices] for k in ("scores", "features", "gates")}
    return dict(**tables, indices=indices, k=data["k"], width=data["width"],
                dim=len(data["features"][0]),
                experts=data["experts"][rank * m:(rank + 1) * m])


def exchange(x, send, recv, events):
    buf = x.contiguous().view(-1)
    out = torch.empty(sum(recv), dtype=torch.int64)
    dist.all_to_all_single(out, buf, recv, send)
    events.append(dict(op="all_to_all", dtype="int64", input=buf.tolist(),
                       output=out.tolist(), send=send, recv=recv))
    return out


def compute(rank, shard, fault):
    def tensor(rows):
        return torch.tensor(rows, dtype=torch.int64)

    events, rows = [], []
    world, m = dist.get_world_size(), len(shard["experts"])
    d, k = shard["dim"], shard["k"]
    scores = tensor(shard["scores"]).view(-1, world * m)
    gates = tensor(shard["gates"]).view_as(scores)
    features = tensor(shard["features"]).view(-1, d)
    ids = tensor(shard["indices"])
    selected = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
    experts = selected.flatten()
    owners = experts // m
    order = owners.argsort(stable=True)
    counts = torch.bincount(owners, minlength=world)
    block = [1] * world
    incoming = exchange(counts, block, block, events)
    jobs = (ids[:, None] * k + torch.arange(k)).flatten()
    packets = torch.cat((jobs[:, None], (experts % m)[:, None],
                         features.repeat_interleave(k, dim=0)), dim=1)[order]
    if fault == "dispatch" and rank == 0:
        packets[0, 2] += 1
    received = exchange(packets, (counts * (2 + d)).tolist(),
                        (incoming * (2 + d)).tolist(), events).view(-1, 2 + d)
    replies = torch.full((len(received), 2), -1, dtype=torch.int64)
    for local, layer in enumerate(shard["experts"]):
        positions = torch.where(received[:, 1] == local)[0].flip(0)
        offsets = torch.full((shard["width"],), -1, dtype=torch.int64)
        offsets[1:len(positions) + 1] = positions
        live = offsets >= 0
        inputs = torch.zeros(shard["width"], d, dtype=torch.int64)
        inputs[live] = received[offsets[live], 2:]
        up, bias = tensor(layer["up"]), tensor(layer["bias"])
        down, shift = tensor([layer["down"]]), tensor([layer["shift"]])
        target = rank == 1 and local == 0
        if fault == "worker_input" and target:
            inputs[1, 0] += 1
        if fault == "worker_model" and target:
            shift[0] += 1
        hidden = F.relu(F.linear(inputs, up, bias))
        values = F.linear(hidden, down, shift).flatten()
        if fault == "worker_output" and target:
            values[1] += 1
        result = torch.stack((received[offsets[live], 0], values[live]), dim=1)
        scatter = offsets[live]
        if fault == "worker_scatter" and target:
            scatter = scatter.flip(0)
        replies[scatter] = result
        slots = [None] * shard["width"]
        for i in torch.where(live)[0].tolist():
            pos = int(offsets[i])
            slots[i] = dict(offset=pos, job=int(received[pos, 0]), features=inputs[i].tolist(),
                            hidden=hidden[i].tolist(), value=int(values[i]))
        weights = dict(up=up.tolist(), bias=bias.tolist(), down=down[0].tolist(), shift=int(shift[0]))
        rows.append(dict(layer=weights, slots=slots))
    returned = exchange(replies, (incoming * 2).tolist(), (counts * 2).tolist(), events).view(-1, 2)
    inverse = order.argsort()
    restored = returned[inverse, 1].view(-1, k)
    weights = gates.gather(1, selected)
    combined = (restored * weights).sum(dim=1)
    return dict(rank=rank, events=events, rows=rows, inverse=inverse.view(-1, k).tolist(),
                weights=weights.tolist(), restored=restored.tolist(), combined=combined.tolist())


def worker(rank, folder, world):
    dist.init_process_group("gloo", init_method=(folder / "rdzv").as_uri(), world_size=world,
                            rank=rank, timeout=timedelta(seconds=60))
    try:
        inputs = json.loads((folder / f"input-{rank}.json").read_text())
        save(folder / f"rank-{rank}.json", [compute(rank, s, fault) for s, fault in inputs])
    finally:
        dist.destroy_process_group()


def dense(data):
    """Independent single-process evaluation using batched contractions, no worker buffers."""
    x = torch.tensor(data["features"])
    experts = data["experts"]
    up, bias, down, shift = [torch.tensor([e[k] for e in experts])
                             for k in ("up", "bias", "down", "shift")]
    h = torch.einsum("td,ehd->teh", x, up) + bias
    outputs = torch.einsum("teh,eh->te", h.clamp_min(0), down) + shift
    idx = torch.tensor([sorted(range(len(row)), key=lambda j: (-row[j], j))[:data["k"]]
                        for row in data["scores"]])
    return (outputs.gather(1, idx).flatten().tolist(),
            (outputs * torch.tensor(data["gates"])).gather(1, idx).sum(1).tolist())


def assemble(data, records):
    world = len(records)
    trace = {**data, "transport": dict(version=1, group=list(range(world)),
                                     ranks=[dict(rank=r["rank"], events=r["events"]) for r in records]),
             "workers": [r["rows"] for r in records]}
    offsets = [0] * world
    for r in range(1, world):
        offsets[r] = offsets[r - 1] + sum(records[r - 1]["events"][0]["input"])
    local = [0] * world
    for name in ("inverse", "restored", "weights", "combined"):
        trace[name] = []
    for r in data["sources"]:
        i = local[r]
        local[r] += 1
        trace["inverse"].extend(j + offsets[r] for j in records[r]["inverse"][i])
        for name in ("restored", "weights"):
            trace[name].extend(records[r][name][i])
        trace["combined"].append(records[r]["combined"][i])
    return trace


def capture(world, cases, export):
    replay = None
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for r in range(world):
            save(folder / f"input-{r}.json", [(shard(model(i, world), r), fault) for _, i, fault in cases])
        mp.spawn(worker, (folder, world), nprocs=world)
        runs = [json.loads((folder / f"rank-{r}.json").read_text()) for r in range(world)]
        for (name, i, fault), records in zip(cases, zip(*runs, strict=True), strict=True):
            data = model(i, world)
            trace = assemble(data, records)
            expected = dense(data)
            matches = (trace["restored"], trace["combined"]) == expected
            if fault is None and not matches:
                raise ValueError(f"dense mismatch for {name}")
            if name == "workers":
                baseline = trace
            if fault == "worker_input":
                if not matches or baseline["transport"] != trace["transport"] or trace == baseline:
                    raise ValueError("expected a silent input error with identical wire data")
            if fault == "worker_output" and (matches or trace["combined"] == expected[1]):
                raise ValueError("output fault did not propagate")
            path = folder / f"{name}.json"
            save(path, trace)
            command = [sys.executable, "-S", ROOT / "scripts/workers.py", path]
            paired = name in ("workers", "redistributed")
            if paired:
                command.extend(["--write", folder / "Fresh.lean"])
            check = subprocess.run(command, capture_output=True, text=True, timeout=120)
            if check.returncode != int(fault is not None) or json.loads(check.stdout)["error"] != fault:
                raise ValueError(f"Lean disagreement for {name}: {check}")
            if paired:
                replay = (folder / "Fresh.lean").read_text(encoding="utf-8")
            if name.startswith("workers") or name == "redistributed":
                save(export / path.name, trace)
    return replay


def compare_shards(first, second):
    # Only sources generated just now in the two private capture directories.
    other = second.removeprefix("import Moe.Workers\n").replace("WorkerReplay", "FourRanks")
    combined = first + other + """
example : WorkerReplay.sample.world = 2 ∧ FourRanks.sample.world = 4 ∧
    WorkerReplay.sample.sources ≠ FourRanks.sample.sources := by decide +kernel

example : WorkerReplay.sample.combined = FourRanks.sample.combined ∧
    WorkerReplay.sample.restored = FourRanks.sample.restored := by
  apply Moe.Workers.Trace.redistribute WorkerReplay.checked FourRanks.checked <;> rfl
"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Redistribute.lean"
        path.write_text(combined, encoding="utf-8")
        subprocess.run(["lake", "env", "lean", "--trust=0", "-s64000", "-DwarningAsError=true",
                        f"--root={tmp}", path], check=True, cwd=ROOT, timeout=90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--extended", action="store_true", help="run eight more batches and three faults")
    args = parser.parse_args()
    groups = {2: PUBLISHED + (EXTRA if args.extended else ())}
    if args.extended:
        groups[3] = (("three-ranks", 8, None),)
        groups[4] = (("four-ranks", 9, None), ("redistributed", "redistributed", None))
    args.export.mkdir(parents=True, exist_ok=True)
    fresh = {world: capture(world, cases, args.export) for world, cases in groups.items()}
    if args.extended:
        compare_shards(fresh[2], fresh[4])
    all_cases = [c for cases in groups.values() for c in cases]
    print(json.dumps(dict(ranks=list(groups) if args.extended else 2, captures=len(all_cases),
                          faults=sum(1 for _, _, f in all_cases if f),
                          torch=torch.__version__, backend="gloo")))


if __name__ == "__main__":
    main()
