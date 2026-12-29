"""Scratch initialization, terminal J pretraining, joint PPO with menu replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from g26_eval import encode
from g26_train import checkpoint
from g65_schedule import tasks as pre_tasks
from g71_credit import evidence
from g74_mix import BIN
from g74_mix import BIN as PRE_BIN
from g75_collect import collect
from g75_policy import step
from g82_schedule import PLAN, curriculum, tasks
from g83_policy import rollout
from g83_train import SAVES, birth
from g85_play import BASE, PRE, STEPS
from g85_policy import joint
from v8_collect import digest


def run(arm, workers, dest):
    dest.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    first = "full"
    plan = curriculum(first)
    plan_path = PLAN
    if arm == "late":
        from g85_bank import schedule

        plan, plan_path = schedule(plan)
    memory = []
    net = birth(arm)
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    current = dest / "current"
    metadata = {
        "sources": sources(),
        "actor": arm,
        "code": digest(Path(__file__)),
        "runner": digest(BIN),
        "plan": digest(plan_path),
        "pre_runner": digest(PRE_BIN),
        "weights": {"0": checkpoint(net, dest / "step0")},
    }
    with ThreadPoolExecutor(workers) as pool, (dest / "train.jsonl").open("x") as f:
        for i in range(STEPS):
            net.warm = i < PRE
            if i == PRE:
                anchor = deepcopy(net).eval().requires_grad_(False)
            source = net.export(current)
            if net.warm:
                data = list(pool.map(collect, pre_tasks(first, current, plan, i)))
                stats = step(net, opt, data, first)
            else:
                data = list(pool.map(rollout, tasks(first, current, plan, i)))
                stats = joint(net, opt, data, anchor, memory, i, arm)
            if stats["maxerr"] > 5e-4:
                raise ValueError("sampler mismatch")
            stats.update(step=i + 1, source=source, outcomes=evidence(data))
            print(encode(stats), file=f, flush=True)
            if i + 1 in SAVES:
                metadata["weights"][str(i + 1)] = checkpoint(net, dest / f"step{i + 1}")
            print(arm, i + 1, stats["reward"], stats["steps"], flush=True)
    if metadata["sources"] != sources():
        raise ValueError("inputs changed")
    metadata["log"] = digest(dest / "train.jsonl")
    (dest / "complete.json").write_text(encode(metadata))


def sources():
    names = [
        "g85_train.py",
        "g85_play.py",
        "g85_policy.py",
        "GRAPH85_PLAN.md",
        "g84_policy.py",
        "g83_collect.py",
        "g83_policy.py",
        "g73_policy.py",
        "g75_policy.py",
        "g75_collect.py",
        "g74_model.py",
        "g82_schedule.py",
        "joyrm/settled30.py",
    ]
    return {p: digest(Path(p)) for p in names}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=("rank", "flat", "late"))
    ap.add_argument("workers", type=int, default=4, nargs="?")
    args = ap.parse_args()
    dest = BASE / args.arm
    with patch.object(
        torch, "load", side_effect=AssertionError("unexpected checkpoint read")
    ):
        run(args.arm, args.workers, dest)
