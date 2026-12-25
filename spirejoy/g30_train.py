"""Matched end-to-end policy comparisons with optional extended settlement."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from g26_eval import HEROES, identity
from g26_model import Scratch
from g26_train import checkpoint
from g27_graph import COEFS
from g29_train import update
from g30_build import BIN
from g30_rollout import ARMS, BASE, OUT, PRE, STEPS, collect, phase
from v8_collect import digest


def hashes():
    src = (
        "g28_build.py",
        "knowledge/combat28.rs",
        "g28_train.py",
        "g28_rollout.py",
        "joyrm/combat28.py",
        "g27_train.py",
        "g26_model.py",
        "joyrm/scratch27.py",
        "v9_score.py",
        "GRAPH30_PLAN.md",
        "g30_build.py",
        "g30_train.py",
        "g30_rollout.py",
        "joyrm/settled30.py",
        "g29_train.py",
        "joyrm/curriculum29.py",
        BIN,
    )
    return {str(x): digest(Path(x)) for x in src}


def init():
    net = Scratch()
    net.load_state_dict(
        torch.load(PRE / "scratch.pt", map_location="cpu", weights_only=True)
    )
    net.edges.requires_grad_(False)
    locks = json.loads(Path("results/graph29.json").read_text())["locks"]["delayed"][
        "model"
    ]
    original = identity(PRE)
    if not torch.equal(net.edges, torch.tensor(COEFS["strong"])) or any(
        original[k] != locks[k] for k in ("build", "combat")
    ):
        raise ValueError("unexpected parent")
    return net


def train(arm, steps, jobs, label):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = OUT / label
    root.mkdir(parents=True, exist_ok=False)
    net = init()
    policy = root / "current"
    if net.export(policy) != identity(PRE):
        raise ValueError("changed initial policy")
    (root / "protocol.json").write_text(
        json.dumps(
            {"source": hashes(), "arm": arm, "steps": steps, "initial": identity(PRE)}
        )
    )
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.001, eps=1e-6
    )
    with ThreadPoolExecutor(jobs) as pool, (root / "history.jsonl").open("x") as log:
        for i in range(steps):
            clock = time.monotonic()
            start = net.export(policy)
            work = [
                (
                    policy,
                    h,
                    BASE + i * 8 + n,
                    s,
                    root / f"{n}-{h}-{s}.bin",
                    s == 1 and n % 2 == 0,
                )
                for n in range(8)
                for h in HEROES
                for s in (1, 2)
            ]
            episodes = list(pool.map(lambda j: collect(*j, arm=arm), work))
            stage = phase(arm, i)
            status = update(
                net, opt, episodes, "win" if arm == "win" else "delayed", stage
            )
            forks = [r["tactics"] for _, rs in episodes for r in rs if "tactics" in r]
            status["combat"].update(
                hard=sum(int(tt[0]["hard"]) for tt in forks),
                extended=sum(o["extended"] for tt in forks for o in tt),
                hard_switch=sum(
                    int(tt[0]["hard"] and len({o["clear"] for o in tt}) > 1)
                    for tt in forks
                ),
            )
            status["seconds"] = time.monotonic() - clock
            cells = {}
            for h in HEROES:
                cells[h] = {
                    k: sum(r[k] for r, _ in episodes if r["hero"] == h)
                    for k in ("floor", "joy", "cleared", "won", "acts", "cap", "steps")
                }
            item = dict(step=i + 1, start=start, phase=stage, cells=cells, **status)
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            print(
                i + 1,
                [round(v["floor"] / 16, 2) for v in cells.values()],
                sum(v["acts"] for v in cells.values()),
                status["combat"]["clear_switch"],
                status["steps"],
                round(time.monotonic() - clock, 2),
                flush=True,
            )
            if (i + 1) % 16 == 0 or i + 1 == steps:
                checkpoint(net, root / f"step{i + 1}")
    (root / "complete.json").write_text(json.dumps(identity(root / f"step{steps}")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--label")
    args = p.parse_args()
    train(args.arm, args.steps, args.jobs, args.label or args.arm)
