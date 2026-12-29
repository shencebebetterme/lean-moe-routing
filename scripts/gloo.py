"""Capture two real Gloo exchanges and compare sparse and dense PyTorch outputs."""
import argparse
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
WORLD = 2
CASES = 13


def inputs(case):
    torch.manual_seed(367 + case)
    if case == 0:
        scores = torch.tensor([[9, 8, 3, 2], [4, 7, 9, 2], [2, 4, 7, 9], [3, 1, 8, 9]])
        sources = torch.tensor([0, 0, 1, 1])
        k = 2
    else:
        scores = torch.randint(-4, 5, (3 + case, 4))
        sources = torch.randint(WORLD, (len(scores),))
        k = case % 4 + 1
    gates = torch.randint(-3, 6, scores.shape)
    tokens = torch.arange(len(scores)) * 3 - 4
    # Stable sort gives lower expert IDs priority on equal scores.
    selected = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
    return scores, sources, gates, tokens, selected


def exchange(buffer, send, recv):
    out = torch.empty(sum(recv), dtype=torch.int64)
    dist.all_to_all_single(out, buffer.contiguous(), recv, send)
    return out, dict(op="all_to_all", dtype="int64", input=buffer.tolist(),
                     output=out.tolist(), send=send, recv=recv)


def rank_case(case, rank):
    scores, sources, gates, tokens, selected = inputs(case)
    k = selected.size(1)
    owners = selected.flatten() // 2
    counts = torch.bincount(sources.repeat_interleave(k) * WORLD + owners,
                            minlength=WORLD**2).view(WORLD, WORLD)
    ids = torch.where(sources.repeat_interleave(k) == rank)[0]
    ids = ids[owners[ids].argsort(stable=True)]
    received, forward = exchange(ids, counts[rank].tolist(), counts[:, rank].tolist())
    result = torch.empty_like(received)
    slots, observed = [], []
    for local in range(2):
        expert = rank * 2 + local
        # Reverse the worker queue and leave a hole at the front of each row.
        positions = torch.where(selected.flatten()[received] == expert)[0].flip(0)
        jobs = received[positions]
        value = tokens[jobs // k] * (expert + 2) - expert
        result[positions] = value
        pad = len(scores) - len(jobs)
        slots.append([None] + [list(divmod(i, k)) for i in jobs.tolist()] + [None] * pad)
        observed.append([None] + value.tolist() + [None] * pad)
    returned, back = exchange(result, forward["recv"], forward["send"])
    inverse = ids.argsort()
    restored = returned[inverse]
    weights = gates.gather(1, selected)[sources == rank]
    combined = (restored.view(-1, k) * weights).sum(1)
    return dict(rank=rank, events=[forward, back], slots=slots, observed=observed,
                combined=combined.tolist(), restored=restored.tolist(), weights=weights.flatten().tolist())


def worker(rank, folder):
    dist.init_process_group("gloo", init_method=(folder / "rdzv").as_uri(), world_size=WORLD,
                            rank=rank, timeout=timedelta(seconds=45))
    try:
        data = [rank_case(case, rank) for case in range(CASES)]
        (folder / f"{rank}.json").write_text(json.dumps(data))
    finally:
        dist.destroy_process_group()


def assemble(case, records):
    scores, sources, gates, tokens, selected = inputs(case)
    k = selected.size(1)
    # Dense single-process oracle computes every expert before gathering.
    experts = torch.arange(scores.size(1))
    responses = tokens[:, None] * (2 + experts) - experts
    oracle = (gates * responses).gather(1, selected).sum(1)
    combined = torch.empty_like(oracle)
    restored = torch.empty_like(selected)
    weights = torch.empty_like(selected)
    for r in records:
        mask = sources == r["rank"]
        combined[mask] = torch.tensor(r["combined"], dtype=torch.int64)
        for table, key in ((restored, "restored"), (weights, "weights")):
            table[mask] = torch.tensor(r[key], dtype=torch.int64).reshape(-1, k)
    torch.testing.assert_close(combined, oracle, rtol=0, atol=0)
    inverse = torch.tensor([i for r in records for i in r["events"][0]["input"]]).argsort()
    model = dict(k=k, perRank=2, width=len(scores)+1, scores=scores.tolist(),
                 gates=gates.tolist(), responses=responses.tolist(), sources=sources.tolist(),
                 slots=[r["slots"] for r in records], observed=[r["observed"] for r in records],
                 inverse=inverse.tolist(), restored=restored.flatten().tolist(),
                 weights=weights.flatten().tolist(), combined=combined.tolist())
    wire = dict(version=1, group=list(range(WORLD)),
                ranks=[dict(rank=r["rank"], events=r["events"]) for r in records])
    return model, wire


def save(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=Path, help="write fixtures in this directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        mp.spawn(worker, (folder,), nprocs=WORLD)
        captures = [json.loads((folder / f"{r}.json").read_text()) for r in range(WORLD)]
        for case, records in enumerate(zip(*captures, strict=True)):
            model, wire = assemble(case, records)
            a, b = folder / "ep.json", folder / "ep-transport.json"
            save(a, model)
            save(b, wire)
            out = subprocess.check_output([ROOT / ".lake/build/bin/moe", "--ep", a, b])
            if json.loads(out)["combined"] != model["combined"]:
                raise ValueError(f"disagreement at case {case}")
            if case == 0 and args.export:
                args.export.mkdir(exist_ok=True, parents=True)
                save(args.export / a.name, model)
                save(args.export / b.name, wire)
                # Both endpoints agree on a wrong permutation. Counts are unchanged.
                event = wire["ranks"][0]["events"][0]
                for key in ("input", "output"):
                    event[key][:2] = reversed(event[key][:2])
                save(args.export / "ep-transport-bad.json", wire)
    print(f"Checked {CASES} two-rank Gloo traces against dense PyTorch and Lean.")


if __name__ == "__main__":
    main()
