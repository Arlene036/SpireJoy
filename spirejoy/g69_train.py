"""Matched continuation from the self-trained scratch pretraining checkpoint."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

import g64_collect
import g66_train
from g26_eval import encode, identity
from g26_train import checkpoint
from g62_schedule import stamp
from g65_schedule import tasks
from g68_train import lock as upstream
from g68_train import restore
from g69_play import ARMS, BASE, BIN, KEYS, PRE, STEPS, configured
from g69_policy import step
from g69_schedule import PLAN, schedule
from v8_collect import digest


def parent(name):
    if name not in KEYS:
        raise ValueError(name)
    return name if name in ("win", "bare") else "full"


def lock():
    return {
        **upstream(),
        **{
            str(p): digest(Path(p))
            for p in (
                BIN,
                "g68_train.py",
                "g69_train.py",
                "g69_play.py",
                "g69_mix.py",
                "g69_policy.py",
                "g69_bank.py",
                "g69_repair.py",
                "g69_schedule.py",
                "GRAPH69_PLAN.md",
                PLAN,
                "results/graph69-training.json",
            )
        },
    }


def save(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def train(name, n):
    arm = parent(name)
    plan = schedule()
    net, opt, origin = restore(arm)
    anchor = (
        deepcopy(net).eval().requires_grad_(False)
        if name not in ("free", "coupled")
        else None
    )
    style = ARMS[name].horizon
    src = lock()
    root = BASE / name
    root.mkdir(exist_ok=True, parents=True)
    folder = root / "current"
    journal = root / "resume.pt"
    if (root / "training.json").exists():
        info(name)
        return
    if journal.exists():
        state = torch.load(journal, weights_only=True)
        if state["source"] != src or state["name"] != name:
            raise ValueError("training inputs changed")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["adam"])
        rows = state["records"]
    else:
        if (root / "train.jsonl").exists():
            raise ValueError("log without journal")
        if checkpoint(net, root / f"step{PRE}") != origin["weights"][str(PRE)]:
            raise ValueError("pretraining drift")
        rows = []
    initial = identity(root / f"step{PRE}")
    if initial != origin["weights"][str(PRE)]:
        raise ValueError("wrong actor")
    log = root / "train.jsonl"
    log.write_text("".join(encode(r) + "\n" for r in rows))
    with (
        patch.object(g64_collect, "configured", configured),
        ThreadPoolExecutor(n) as pool,
        log.open("a") as f,
    ):
        for i in range(PRE + len(rows), STEPS):
            key = net.export(folder)
            jobs = [(*t[:-2], style, t[-1]) for t in tasks(arm, folder, plan, i)]
            data = list(pool.map(g64_collect.collect, jobs))
            stats = step(net, opt, data, arm, style, anchor)
            r = g66_train.batch_record(data, key, i, stats)
            rows.append(r)
            save(
                journal,
                {
                    "source": src,
                    "name": name,
                    "net": net.state_dict(),
                    "adam": opt.state_dict(),
                    "records": rows,
                },
            )
            print(encode(r), file=f, flush=True)
            print(
                name,
                i + 1,
                len(r["signals"]),
                stats["options"],
                stats["steps"],
                stats["maxerr"],
                flush=True,
            )
    weights = {str(PRE): initial, str(STEPS): checkpoint(net, root / f"step{STEPS}")}
    if src != lock():
        raise ValueError("training inputs changed")
    obj = {
        "name": name,
        "arm": arm,
        "source": src,
        "start": PRE,
        "style": style,
        "anchor": anchor is not None,
        "parent": digest(g66_train.BASE / arm / "training.json"),
        "adam": origin["adam"],
        "weights": weights,
        "schedule": stamp(plan),
        "history": digest(log),
        "tensors": {k: digest(root / f"step{k}/scratch.pt") for k in weights},
    }
    (root / "pending").write_text(encode(obj))
    (root / "pending").replace(root / "training.json")
    info(name)


def info(name):
    root = BASE / name
    obj = json.loads((root / "training.json").read_text())
    arm = parent(name)
    origin = g66_train.info(arm)
    if (
        obj["name"] != name
        or obj["source"] != lock()
        or obj["history"] != digest(root / "train.jsonl")
        or obj["parent"] != digest(g66_train.BASE / arm / "training.json")
        or obj["weights"][str(PRE)] != origin["weights"][str(PRE)]
        or obj["adam"] != origin["adam"]
        or obj["schedule"] != stamp(schedule())
    ):
        raise ValueError("changed training data")
    for k, w in obj["weights"].items():
        p = root / f"step{k}"
        if identity(p) != w or digest(p / "scratch.pt") != obj["tensors"][k]:
            raise ValueError("changed policy")
    return obj


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
