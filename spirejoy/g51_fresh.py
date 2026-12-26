"""Independent two-stage replication. Both policies start with newly drawn weights."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch
from g26_train import checkpoint
from g27_graph import COEFS
from g27_train import update
from g31_fresh import advantage_changes, collect, sources, suppress_victory
from g51_bank import ROOT as RUNS
from v8_collect import digest

OUT = RUNS / "restart"
SEED = 511203
START = 143100000
STEPS = 128
PRETRAIN = 64


def hashes():
    return {
        **sources(),
        **{
            s: digest(Path(s))
            for s in (
                "g51_fresh.py",
                "GRAPH51_PLAN.md",
                "g51_bank.py",
                "g27_graph.py",
            )
        },
    }


def train(arm, workers):
    if arm not in ("fresh", "victory"):
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / arm
    net = Scratch(seed=SEED)
    net.edges.requires_grad_(False)
    net.edges.copy_(torch.tensor(COEFS["strong"]))
    root.mkdir(parents=True, exist_ok=False)
    initial = checkpoint(net, root / "step0")
    origin = hashes()
    (root / "protocol.json").write_text(
        json.dumps({"arm": arm, "initial": initial, "source": origin})
    )
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    folder = root / "current"
    with ThreadPoolExecutor(workers) as pool, (root / "history.jsonl").open("x") as log:
        for i in range(STEPS):
            start = net.export(folder)
            jobs = [
                (
                    folder,
                    h,
                    START + 8 * i + n,
                    s,
                    root / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            data = list(pool.map(lambda job: collect(*job, full=True), jobs))
            stripped = suppress_victory(data)
            phase = "win" if arm == "victory" else "pre" if i < PRETRAIN else "joint"
            changed = (
                advantage_changes(stripped, data)
                if any(
                    x["won"]
                    or any(b["won"] for row in rows for b in row.get("branches", []))
                    for x, rows in data
                )
                else 0
            )
            stats = update(
                net,
                opt,
                stripped if phase == "pre" else data,
                "win" if phase == "win" else "joint",
            )
            cells = {
                h: {
                    k: sum(r[k] for r, _ in data if r["hero"] == h)
                    for k in ("won", "floor", "joy", "acts", "cap")
                }
                for h in HEROES
            }
            branch_wins = sum(
                b["won"]
                for _, rows in data
                for r in rows
                for b in r.get("branches", [])
            )
            if any(v["cap"] for v in cells.values()):
                raise ValueError("capped trajectory")
            row = dict(
                step=i + 1,
                start=start,
                phase=phase,
                cells=cells,
                changed=changed,
                branch_wins=branch_wins,
                **stats,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
                print(
                    i + 1,
                    phase,
                    changed,
                    [round(x["floor"] / 16, 2) for x in cells.values()],
                    flush=True,
                )
    if hashes() != origin:
        raise ValueError("changed source")
    (root / "complete.json").write_text(json.dumps(identity(root / f"step{STEPS}")))


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
