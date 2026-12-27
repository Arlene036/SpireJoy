"""Stage two from a verified scratch pretraining checkpoint. No champion imports."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

import g64_collect
import g66_train
import g67_train
from g26_eval import encode, identity
from g26_train import checkpoint
from g62_schedule import stamp
from g64_schedule import get
from g65_policy import PRE, STEPS
from g65_schedule import schedule, tasks
from g68_pilot import BASE, BIN, configured
from v8_collect import digest

KEYS = ("full", "wide", "win", "bare")


def parent(name):
    if name not in KEYS:
        raise ValueError(name)
    return "full" if name == "wide" else name


def search(name):
    return "wide" if name == "wide" else "robust"


def lock():
    return {
        **g67_train.lock(),
        **{
            str(p): digest(Path(p))
            for p in (
                BIN,
                "g68_pilot.py",
                "g68_train.py",
                "g68_mix.py",
                "g65_play.py",
                "GRAPH68_PLAN.md",
            )
        },
    }


def restore(arm):
    metadata = g66_train.info(arm)
    if metadata["start"] != 0 or metadata["arm"] != arm:
        raise ValueError("wrong origin")
    net, opt = g66_train.learner(arm)
    src = g66_train.BASE / arm
    net.load_state_dict(torch.load(src / f"step{PRE}/scratch.pt", weights_only=True))
    opt.load_state_dict(torch.load(src / "adam.pt", weights_only=True))
    return net, opt, metadata


def train(name, n):
    arm = parent(name)
    net, opt, origin = restore(arm)
    plan = schedule(get())
    root = BASE / name
    root.mkdir(exist_ok=False, parents=True)
    folder = root / "current"
    weights = {str(PRE): checkpoint(net, root / f"step{PRE}")}
    if weights[str(PRE)] != origin["weights"][str(PRE)]:
        raise ValueError("step 64 mismatch")
    src = lock()
    # One dedicated training process per run. Bind the new search to the
    # frozen trajectory reader before starting any of its worker threads.
    with (
        patch.object(g64_collect, "configured", configured),
        ThreadPoolExecutor(n) as pool,
        (root / "train.jsonl").open("x") as log,
    ):
        for i in range(PRE, STEPS):
            key = net.export(folder)
            jobs = [(*t[:-2], search(name), t[-1]) for t in tasks(arm, folder, plan, i)]
            data = list(pool.map(g64_collect.collect, jobs))
            stats = g67_train.step(net, opt, data, arm, False)
            record = g66_train.batch_record(data, key, i, stats)
            print(encode(record), file=log, flush=True)
            if i % 4 == 3 or i == PRE:
                print(
                    name,
                    i + 1,
                    len(record["signals"]),
                    stats["options"],
                    stats["steps"],
                    stats["maxerr"],
                    flush=True,
                )
    weights[str(STEPS)] = checkpoint(net, root / f"step{STEPS}")
    if src != lock():
        raise ValueError("training inputs changed")
    obj = {
        "arm": arm,
        "name": name,
        "start": PRE,
        "source": src,
        "schedule": stamp(plan),
        "weights": weights,
        "tensors": {k: digest(root / f"step{k}/scratch.pt") for k in weights},
        "history": digest(root / "train.jsonl"),
        "parent": digest(g66_train.BASE / arm / "training.json"),
        "adam": origin["adam"],
        "horizon": search(name),
    }
    (root / "pending").write_text(encode(obj))
    (root / "pending").replace(root / "training.json")
    info(name)


def info(name):
    root = BASE / name
    m = json.loads((root / "training.json").read_text())
    arm = parent(name)
    origin = g66_train.info(arm)
    if (
        m["name"] != name
        or m["source"] != lock()
        or m["history"] != digest(root / "train.jsonl")
        or m["parent"] != digest(g66_train.BASE / arm / "training.json")
        or m["weights"][str(PRE)] != origin["weights"][str(PRE)]
        or m["adam"] != origin["adam"]
    ):
        raise ValueError("changed inputs")
    for k, w in m["weights"].items():
        p = root / f"step{k}"
        if identity(p) != w or digest(p / "scratch.pt") != m["tensors"][k]:
            raise ValueError("changed weights")
    return m


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
