"""Matched continuation from the self-trained scratch pretraining checkpoint."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import torch

import g66_train
import g73_collect
from g26_eval import encode, identity
from g26_train import checkpoint
from g62_schedule import stamp
from g65_schedule import tasks
from g68_train import restore
from g69_train import lock as upstream
from g70_mix import BIN
from g71_credit import evidence
from g72_schedule import PLAN
from g73_play import ARMS, BASE, KEYS, PRE, STEPS, schedule
from g73_policy import step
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
                "g73_collect.py",
                "g71_credit.py",
                "g55_bank.py",
                "g64_schedule.py",
                "g71_play.py",
                "g70_mix.py",
                "g70_pilot.py",
                "g73_train.py",
                "g73_policy.py",
                "g72_policy.py",
                "GRAPH73_PLAN.md",
                "g73_play.py",
                "g72_schedule.py",
                "g69_policy.py",
                "GRAPH72_PLAN.md",
                "results/graph72-training.json",
                "g71_schedule.py",
                "GRAPH71_PLAN.md",
                PLAN,
                "results/graph71-training.json",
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
    anchor = deepcopy(net).eval().requires_grad_(False)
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
        ThreadPoolExecutor(n) as pool,
        log.open("a") as f,
    ):
        for i in range(PRE + len(rows), STEPS):
            key = net.export(folder)
            jobs = [
                (*t[:3], t[3] + 7100000, *t[4:-2], style, t[-1])
                for t in tasks(arm, folder, plan, i)
            ]
            data = list(pool.map(g73_collect.collect, jobs))
            stats = step(net, opt, data, arm, style, anchor, name)
            r = g66_train.batch_record(data, key, i, stats)
            r["objective"] = name
            if name == "future":
                r["fork_reward"] = "J/2+W/4+L/4"
            r["outcomes"] = evidence(data)
            if len(r["outcomes"]) != r["used_drafts"]:
                raise ValueError("draft coverage")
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
