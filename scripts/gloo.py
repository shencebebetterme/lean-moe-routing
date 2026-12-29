"""Capture two real Gloo exchanges and compare sparse and dense PyTorch outputs."""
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

ROOT = Path(__file__).resolve().parents[1]
WORLD = 2
EQUAL = 13
EMPTY = 14
FAULT = 15


def inputs(case):
    case = EQUAL if case == FAULT else case
    torch.manual_seed(367 + case)
    if case == 0:
        scores = torch.tensor([[9, 8, 3, 2], [4, 7, 9, 2], [2, 4, 7, 9], [3, 1, 8, 9]])
        sources = torch.tensor([0, 0, 1, 1])
        k = 2
    elif case == EQUAL:
        scores = torch.tensor([[1, 3, 9, 8], [9, 7, 3, 4], [9, 3, 8, 4], [7, 8, 9, 4]])
        sources = torch.tensor([1, 0, 0, 1])
        k = 2
    elif case == EMPTY:
        # Rank 0 sends all its jobs to rank 1. One side of each exchange is empty.
        scores = torch.tensor([[1, 0, 9, 8], [1, 0, 8, 9]])
        sources = torch.tensor([0, 0])
        k = 2
    else:
        scores = torch.randint(-4, 5, (3 + case, 4))
        sources = torch.randint(WORLD, (len(scores),))
        k = case % 4 + 1
    gates = torch.randint(-3, 6, scores.shape)
    tokens = torch.arange(len(scores)) * 3 - 4
    if case == EQUAL:
        tokens.fill_(1)  # The affine experts now all return 2.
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
        jobs = torch.full((len(scores) + 1,), -1, dtype=torch.int64)
        jobs[1:1 + len(positions)] = received[positions]
        live = jobs >= 0
        value = tokens[jobs.clamp_min(0) // k] * (expert + 2) - expert
        result[positions] = value[live]
        slots.append([list(divmod(i, k)) if i >= 0 else None for i in jobs.tolist()])
        observed.append([v if active else None for v, active in zip(value.tolist(), live.tolist())])
    returned, back = exchange(result, forward["recv"], forward["send"])
    inverse = ids.argsort()
    if case == FAULT and rank == 0:
        # Corrupt the actual gather before it runs. Equal scalars mask the fault.
        inverse[:2] = inverse[:2].flip(0)
    restored = returned[inverse]
    weights = gates.gather(1, selected)[sources == rank]
    combined = (restored.view(-1, k) * weights).sum(1)
    return dict(rank=rank, events=[forward, back], slots=slots, observed=observed,
                inverse=inverse.tolist(), combined=combined.tolist(), restored=restored.tolist(),
                weights=weights.flatten().tolist())


def worker(rank, folder):
    dist.init_process_group("gloo", init_method=(folder / "rdzv").as_uri(), world_size=WORLD,
                            rank=rank, timeout=timedelta(seconds=45))
    try:
        data = [rank_case(case, rank) for case in range(FAULT + 1)]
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
    inverse = torch.empty_like(selected)
    offset = 0
    for r in records:
        mask = sources == r["rank"]
        # Convert the recorded source-local inverse to offsets in the rank-major buffer.
        local = torch.tensor(r["inverse"], dtype=torch.int64)
        inverse[mask] = local.reshape(-1, k) + offset
        offset += len(r["events"][0]["input"])
        combined[mask] = torch.tensor(r["combined"], dtype=torch.int64)
        for table, key in ((restored, "restored"), (weights, "weights")):
            table[mask] = torch.tensor(r[key], dtype=torch.int64).reshape(-1, k)
    torch.testing.assert_close(restored, responses.gather(1, selected), rtol=0, atol=0)
    torch.testing.assert_close(weights, gates.gather(1, selected), rtol=0, atol=0)
    torch.testing.assert_close(combined, oracle, rtol=0, atol=0)
    model = dict(k=k, perRank=2, width=len(scores)+1, scores=scores.tolist(),
                 gates=gates.tolist(), responses=responses.tolist(), sources=sources.tolist(),
                 slots=[r["slots"] for r in records], observed=[r["observed"] for r in records],
                 inverse=inverse.flatten().tolist(), restored=restored.flatten().tolist(),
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
        if any(len(records) != FAULT + 1 for records in captures):
            raise ValueError("missing per-rank records")
        exe = ROOT / ".lake/build/bin/moe"
        if args.export:
            args.export.mkdir(exist_ok=True, parents=True)
        for case, records in enumerate(zip(*captures, strict=True)):
            model, wire = assemble(case, records)
            a, b = folder / "ep.json", folder / "ep-transport.json"
            save(a, model)
            save(b, wire)
            check = subprocess.run([exe, "--ep", a, b], capture_output=True)
            if case == EQUAL:
                equal, transport = model, wire
                if args.export:
                    save(args.export / "ep-equal.json", model)
                    save(args.export / "ep-equal-transport.json", wire)
            if case == FAULT:
                if wire != transport or model == equal or {**model, "inverse": equal["inverse"]} != equal:
                    raise ValueError("expected only the captured inverse to change")
                if check.returncode != 1 or json.loads(check.stdout).get("error") != "inverse":
                    raise ValueError(f"missed corrupted inverse: {check}")
                if args.export:
                    save(args.export / "ep-equal-bad.json", model)
            elif check.returncode != 0 or json.loads(check.stdout)["combined"] != model["combined"]:
                raise ValueError(f"disagreement at case {case}: {check}")
            cert = folder / "EP.lean"
            cert.write_bytes(subprocess.check_output([exe, "--emit-lean", "--ep", a, b]))
            expect = "reject" if case == FAULT else "accept"
            subprocess.run([sys.executable, ROOT / "scripts/verify_ep.py", a, b, cert,
                            "--expect", expect], check=True, stdout=subprocess.DEVNULL)
            if case == 0 and args.export:
                save(args.export / a.name, model)
                save(args.export / b.name, wire)
                # Both endpoints agree on a wrong permutation. Counts are unchanged.
                event = wire["ranks"][0]["events"][0]
                for key in ("input", "output"):
                    event[key][:2] = reversed(event[key][:2])
                save(args.export / "ep-transport-bad.json", wire)
    print(f"Checked {FAULT} two-rank Gloo traces against dense PyTorch and Lean.")
    print("Lean also rejected an equal-response inverse fault invisible in the dense output.")
    print(f"Verified all {FAULT + 1} paired certificates in the Lean kernel.")


if __name__ == "__main__":
    main()
