"""Scratch initialization, terminal J pretraining, joint PPO with menu replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

import torch

import g89_collect
from g26_eval import encode
from g26_train import checkpoint
from g71_credit import evidence
from g74_mix import BIN as PRE_BIN
from g76_play import configured as original
from g83_train import SAVES
from g86_warm import folder, resume
from g87_schedule import FROZEN, curriculum
from g88_bank import INDEX, load
from g89_collect import rollout, tasks
from g89_policy import Tutor, joint
from g90_mix import BIN, configure
from g90_play import BASE, NEW, PRE, STEPS
from v8_collect import digest


def run(arm, workers, dest):
    dest.mkdir(parents=True, exist_ok=False)
    records = load()
    binary = False
    net, opt, warm = resume(binary)
    plan = curriculum()
    memory = {}
    pre = folder(binary)
    for j in SAVES:
        if j <= PRE:
            root = dest / f"step{j}"
            root.mkdir()
            for item in (pre / f"step{j}").iterdir():
                if item.is_file():
                    copyfile(item, root / item.name)
    current = dest / "current"
    metadata = {
        "sources": sources(),
        "actor": arm,
        "code": digest(Path(__file__)),
        "runner": digest(BIN),
        "plan": digest(FROZEN),
        "pre_runner": digest(PRE_BIN),
        "weights": warm["weights"],
        "warm": digest(pre / "complete.json"),
    }

    def runner(*args, **kwargs):
        return configure(
            *original(*args, **kwargs), "long" if arm == "long" else "both"
        )

    # One process per learner. Apply the same sampler to all threads and forks.
    with (
        patch.object(g89_collect, "configured", runner),
        patch.object(
            torch, "load", side_effect=AssertionError("unexpected checkpoint read")
        ),
        ThreadPoolExecutor(workers) as pool,
        (dest / "train.jsonl").open("x") as f,
    ):
        f.write((pre / "train.jsonl").read_text())
        net.warm = False
        anchor = deepcopy(net).eval().requires_grad_(False)
        if net.export(current) != metadata["weights"][str(PRE)]:
            raise ValueError("unverified pretraining")
        tutor = Tutor(net)
        for i in range(PRE, STEPS):
            source = net.export(current)
            if i == PRE and source != metadata["weights"][str(PRE)]:
                raise ValueError("wrong warm checkpoint")
            data = list(pool.map(rollout, tasks("full", current, plan, i)))
            stats = joint(net, opt, data, anchor, memory, i, "full", records)
            stats["transfer"] = tutor.learn(data, i)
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
        "g90_train.py",
        "g90_play.py",
        "g88_policy.py",
        "g89_policy.py",
        "g89_collect.py",
        "g90_mix.py",
        "g74_mix.py",
        "g76_play.py",
        "GRAPH90_PLAN.md",
        "g84_policy.py",
        "g88_bank.py",
        str(INDEX),
        "g86_warm.py",
        "g87_schedule.py",
        "g86_collect.py",
        "g86_policy.py",
        "g85_policy.py",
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
    ap.add_argument("arm", choices=NEW)
    ap.add_argument("workers", type=int, default=4, nargs="?")
    args = ap.parse_args()
    dest = BASE / args.arm
    run(args.arm, args.workers, dest)
