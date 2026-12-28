"""From a fresh initialization to two stages with a shared draft head."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

import g66_train
import g75_train
import g76_train
from g26_eval import encode
from g26_train import checkpoint
from g62_schedule import stamp
from g65_schedule import tasks
from g71_credit import evidence
from g73_train import save
from g76_train import birth, files, read_net
from g78_front import FILE
from g78_play import BASE, KEYS, PRE, STEPS
from g78_policy import collect, step
from g78_schedule import PLAN, curriculum
from v8_collect import digest

SAVES = g75_train.SAVES


def source_arm(name):
    return "full" if name == "joy" else g76_train.source_arm(name)


def lock():
    more = [
        str(PLAN),
        str(FILE),
        "g73_policy.py",
        "g78_schedule.py",
        "g78_front.py",
        "g78_train.py",
        "g78_play.py",
        "g78_policy.py",
        "GRAPH78_PLAN.md",
    ]
    return {**g76_train.lock(), **{f: digest(Path(f)) for f in more}}


def info(name):
    root = BASE / name
    d = json.loads((root / "training.json").read_text())
    if (
        d["name"] != name
        or d["source"] != lock()
        or digest(root / "train.jsonl") != d["history"]
        or stamp(curriculum(name)) != d["schedule"]
    ):
        raise ValueError("stale run")
    for i in SAVES:
        p = root / f"step{i}"
        if (
            files(p) != d["weights"][str(i)]
            or digest(p / "scratch.pt") != d["tensors"][str(i)]
        ):
            raise ValueError("wrong checkpoint")
    return d


def train(name, n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if name not in KEYS:
        raise ValueError(name)
    plan = curriculum(name)
    root = BASE / name
    root.mkdir(exist_ok=True, parents=True)
    src = lock()
    if (root / "training.json").exists():
        info(name)
        return
    arm = "win" if source_arm(name) == "win" else "full"
    net = birth(name)
    opt = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad], lr=0.00065, eps=1e-6
    )
    journal = root / "resume.pt"
    folder = root / "current"
    log = root / "train.jsonl"
    rows = []
    if journal.exists():
        state = torch.load(journal, weights_only=True)
        if state["name"] != name or state["source"] != src:
            raise ValueError("bad journal")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["adam"])
        rows = state["records"]
    else:
        pre = g75_train.BASE / source_arm(name)
        # Our own stage-one weights and Adam state.
        state = torch.load(pre / "pre.pt", weights_only=True)
        if (
            state["source"] != g75_train.lock()
            or state["name"] != source_arm(name)
            or len(state["records"]) != PRE
        ):
            raise ValueError("wrong pretrain")
        opt.load_state_dict(state["adam"])
        rows = state["records"]
        for j in SAVES[:-1]:
            parent = pre / f"step{j}"
            net.load_state_dict(read_net(parent).state_dict())
            if checkpoint(net, root / f"step{j}") != files(parent):
                raise ValueError("different stage one")
        if any(
            not torch.equal(t, state["net"][k]) for k, t in net.state_dict().items()
        ):
            raise ValueError("wrong stage one origin")
    log.write_text("".join(encode(r) + "\n" for r in rows))
    anchor = None
    with ThreadPoolExecutor(n) as pool, log.open("a") as f:
        for i in range(len(rows), STEPS):
            assert i >= PRE
            net.warm = False
            if not net.warm and anchor is None:
                anchor = read_net(root / "step64").requires_grad_(False)
            key = net.export(folder)
            jobs = tasks(arm, folder, plan, i)
            if not net.warm:
                jobs = [
                    (*t[:3], t[3] + 7100000, *t[4:-2], "block", "unit") for t in jobs
                ]
            data = list(pool.map(collect, jobs))
            stats = step(net, opt, data, arm, anchor, name)
            if stats["maxerr"] > 5e-4:
                raise ValueError("sampling disagreement")
            record = g66_train.batch_record(data, key, i, stats)
            record["outcomes"] = evidence(data)
            if len(record["outcomes"]) != record["used_drafts"]:
                raise ValueError("missing menu")
            rows.append(record)
            if i + 1 in SAVES:
                checkpoint(net, root / f"step{i + 1}")
            state = {
                "source": src,
                "net": net.state_dict(),
                "adam": opt.state_dict(),
                "records": rows,
                "name": name,
            }
            save(journal, state)
            print(encode(record), file=f, flush=True)
            print(
                name,
                i + 1,
                len(record["signals"]),
                stats["steps"],
                stats["maxerr"],
                flush=True,
            )
    if lock() != src:
        raise ValueError("inputs changed")
    meta = {
        "name": name,
        "history": digest(log),
        "schedule": stamp(plan),
        "source": src,
        "weights": {str(i): files(root / f"step{i}") for i in SAVES},
        "tensors": {str(i): digest(root / f"step{i}/scratch.pt") for i in SAVES},
    }
    (root / "pending").write_text(encode(meta))
    (root / "pending").replace(root / "training.json")
    info(name)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
