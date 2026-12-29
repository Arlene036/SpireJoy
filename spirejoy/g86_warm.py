"""Pretrain once per reward and save only our own optimizer and tensors."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

from g26_eval import encode
from g26_train import checkpoint
from g65_schedule import tasks
from g71_credit import evidence
from g74_mix import BIN
from g75_collect import collect
from g75_policy import step
from g82_schedule import PLAN, curriculum
from g83_train import SAVES, birth
from g86_play import BASE, PRE
from v8_collect import digest


def fresh():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = birth("rank")
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    return net, opt


def folder(binary):
    return BASE / ("pre_w" if binary else "pre_j")


def lock():
    return {
        str(p): digest(Path(p))
        for p in (
            "g86_warm.py",
            "g86_play.py",
            "GRAPH86_PLAN.md",
            "g75_policy.py",
            "g75_collect.py",
            "g74_model.py",
            "joyrm/settled30.py",
            BIN,
            PLAN,
        )
    }


def warm(binary, workers):
    arm = "win" if binary else "full"
    dest = folder(binary)
    dest.mkdir(parents=True, exist_ok=False)
    net, opt = fresh()
    net.warm = True
    meta = {
        "sources": lock(),
        "weights": {"0": checkpoint(net, dest / "step0")},
        "binary": binary,
    }
    current = dest / "current"
    plan = curriculum("full")
    with ThreadPoolExecutor(workers) as pool, (dest / "train.jsonl").open("x") as f:
        for i in range(PRE):
            source = net.export(current)
            data = list(pool.map(collect, tasks(arm, current, plan, i)))
            stats = step(net, opt, data, arm)
            if stats["maxerr"] > 5e-4:
                raise ValueError("sampler mismatch")
            stats.update(step=i + 1, source=source, outcomes=evidence(data))
            print(encode(stats), file=f, flush=True)
            if i + 1 in SAVES:
                meta["weights"][str(i + 1)] = checkpoint(net, dest / f"step{i + 1}")
            print(arm, i + 1, stats["reward"], stats["steps"], flush=True)
    torch.save((net.state_dict(), opt.state_dict()), dest / "resume.pt")
    if meta["sources"] != lock():
        raise ValueError("inputs changed")
    meta["files"] = {p: digest(dest / p) for p in ("resume.pt", "train.jsonl")}
    (dest / "complete.json").write_text(encode(meta))


def resume(binary):
    root = folder(binary)
    state = json.loads((root / "complete.json").read_text())
    if (
        state["sources"] != lock()
        or state["binary"] != binary
        or any(
            digest(root / p) != state["files"][p] for p in ("resume.pt", "train.jsonl")
        )
    ):
        raise ValueError("unexpected pretraining source")
    net, opt = fresh()
    weights, adam = torch.load(root / "resume.pt", weights_only=True)
    net.load_state_dict(weights)
    opt.load_state_dict(adam)
    return net, opt, state


if __name__ == "__main__":
    with patch.object(
        torch, "load", side_effect=AssertionError("warm start prohibited")
    ):
        warm(bool(int(sys.argv[1])), int(sys.argv[2]))
