"""Shared PPO trainer for horizon, settlement window and failure replay ablations."""

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_train import checkpoint
from g33_train import init
from g34_rollout import collect
from g34_train import hashes as parent_hashes
from g34_train import optimize
from g35_design import ARMS, BASE, OUT, PRE, STEPS
from joyrm.hard35 import failures
from v8_collect import digest


def hashes():
    return {
        **parent_hashes(),
        **{
            s: digest(Path(s))
            for s in (
                "GRAPH35_PLAN.md",
                "g35_design.py",
                "g35_train.py",
                "joyrm/hard35.py",
                "g32_train.py",
                "g32_rollout.py",
            )
        },
    }


def gather(pool, policy, root, arm, i):
    items = [
        (policy, h, BASE + i * 8 + n, s, root / f"{n}-{h}-{s}.bin", s == 1, True)
        for n in range(8)
        for h in HEROES
        for s in (1, 2)
    ]
    fn = partial(
        collect,
        full=arm in ("full", "dense", "focus"),
        auxiliary=partial(failures, apply=arm in ("dense", "focus")),
    )
    return list(pool.map(lambda x: fn(*x), items))


def train(arm, workers):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / arm
    root.mkdir(parents=True, exist_ok=False)
    net = init()
    policy = root / "current"
    start = net.export(policy)
    parent = identity(PRE)
    if (
        start != parent
        or parent
        != json.loads(Path("results/graph34.json").read_text())["locks"]["win"]["model"]
    ):
        raise ValueError("initial weights mismatch")
    protocol = {
        "arm": arm,
        "steps": STEPS,
        "parent": parent,
        "start": start,
        "source": hashes(),
    }
    (root / "protocol.json").write_text(json.dumps(protocol))
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    fields = ("floor", "joy", "cleared", "won", "cap", "acts", "elite", "steps")
    with ThreadPoolExecutor(workers) as pool, (root / "history.jsonl").open("x") as log:
        for i in range(STEPS):
            t = time.monotonic()
            start = net.export(policy)
            episodes = gather(pool, policy, root, arm, i)
            cells = {
                h: {
                    k: sum(g[k] for g, _, _, _ in episodes if g["hero"] == h)
                    for k in fields
                }
                for h in HEROES
            }
            if any(x["cap"] for x in cells.values()):
                raise ValueError("capped episode")
            info = optimize(
                net,
                opt,
                episodes,
                "win" if arm == "win" else "horizon",
                random.Random(BASE + i),
                replay_scale=3 if arm == "focus" else 1,
            )
            row = dict(
                step=i + 1,
                start=start,
                cells=cells,
                seconds=time.monotonic() - t,
                **info,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                [round(x["floor"] / 16, 2) for x in cells.values()],
                sum(x["acts"] for x in cells.values()),
                info["extra"]["used"],
                info["steps"],
                round(row["seconds"], 2),
                flush=True,
            )
            if (i + 1) % 16 == 0:
                checkpoint(net, root / f"step{i + 1}")
    if hashes() != protocol["source"]:
        raise ValueError("changed source")
    (root / "complete.json").write_text(json.dumps(identity(root / f"step{STEPS}")))


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
