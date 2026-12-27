"""From a fresh initialization to two stages with a matched take-head intervention."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import torch

import g66_train
from g26_eval import HEROES, encode, identity
from g26_train import checkpoint
from g62_schedule import stamp
from g64_schedule import get
from g65_schedule import tasks
from g71_credit import evidence
from g73_policy import step
from g73_train import lock as old_lock
from g73_train import save
from g74_collect import collect
from g74_mix import BIN
from g74_model import Policy
from g74_play import BASE, KEYS, PRE, STEPS, schedule
from v8_collect import digest

LATE = BASE / "late-plan.json"
SAVES = (0, 16, 32, 48, 64, 96)


def prepare():
    plan = schedule()
    rng = Random(740)
    pool = get()
    for h in HEROES:
        options = pool[h, "late"]
        ids = sorted(options)
        rng.shuffle(ids)
        for i, b in enumerate(plan[PRE:]):
            # One menu near success every fourth batch, distinct late paths otherwise.
            if i % 4 == 3:
                s, cuts = next(iter(pool[h, "near"].items()))
                prefix = cuts[(i // 4) % len(cuts)]
            else:
                j = i - i // 4
                s = ids[j % len(ids)]
                prefix = options[s][(j // len(ids)) % len(options[s])]
            assert s < 188000000 and prefix
            index = next(
                j for j, (hero, _, k, *_) in enumerate(b) if hero == h and k == "second"
            )
            b[index] = [h, s, "late", prefix, "10"]
    BASE.mkdir(parents=True, exist_ok=True)
    if LATE.exists() and LATE.read_text() != encode(plan):
        raise ValueError("changed curriculum")
    LATE.write_text(encode(plan))
    boost = json.dumps({"coefficients": [4 * x for x in Policy("full").edges.tolist()]})
    if (BASE / "boost.json").exists() and (BASE / "boost.json").read_text() != boost:
        raise ValueError("graph coefficient mismatch")
    (BASE / "boost.json").write_text(boost)


def lock():
    return {
        **old_lock(),
        **{
            str(p): digest(Path(p))
            for p in (
                BIN,
                LATE,
                "g74_mix.py",
                "g74_play.py",
                "g74_collect.py",
                "g74_model.py",
                "g74_train.py",
                "GRAPH74_PLAN.md",
                "g73_train.py",
                "g66_train.py",
            )
        },
    }


def curriculum(name):
    if name not in KEYS:
        raise ValueError(name)
    return json.loads(LATE.read_text()) if name == "late" else schedule()


def read_net(folder):
    net = Policy(folder.parent.name)
    net.load_state_dict(torch.load(folder / "scratch.pt", weights_only=True))
    return net.eval()


def files(p):
    out = identity(p)
    if (p / "gate.e2ew").exists():
        out["gate"] = digest(p / "gate.e2ew")
    return out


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
    plan = curriculum(name)
    root = BASE / name
    root.mkdir(exist_ok=True, parents=True)
    src = lock()
    if (root / "training.json").exists():
        info(name)
        return
    arm = "win" if name == "win" else "full"
    net = Policy(name)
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
    elif name == "late":
        # Immutable stage-one snapshot, never a checkpoint from the original author.
        state = torch.load(BASE / "full" / "pre.pt", weights_only=True)
        if (
            state["source"] != src
            or state["name"] != "full"
            or len(state["records"]) != PRE
        ):
            raise ValueError("wrong pretrain")
        opt.load_state_dict(state["adam"])
        rows = state["records"]
        for j in SAVES[:-1]:
            parent = BASE / "full" / f"step{j}"
            net.load_state_dict(read_net(parent).state_dict())
            if checkpoint(net, root / f"step{j}") != files(parent):
                raise ValueError("different stage one")
        if any(
            not torch.equal(t, state["net"][k]) for k, t in net.state_dict().items()
        ):
            raise ValueError("wrong stage one origin")
    else:
        if log.exists():
            raise ValueError("unexpected orphan")
        checkpoint(net, root / "step0")
    log.write_text("".join(encode(r) + "\n" for r in rows))
    anchor = None
    with ThreadPoolExecutor(n) as pool, log.open("a") as f:
        for i in range(len(rows), STEPS):
            net.warm = i < PRE
            if not net.warm and anchor is None:
                anchor = read_net(root / "step64").requires_grad_(False)
            key = net.export(folder)
            jobs = tasks(arm, folder, plan, i)
            if not net.warm:
                jobs = [
                    (*t[:3], t[3] + 7100000, *t[4:-2], "split", "unit") for t in jobs
                ]
            data = list(pool.map(collect, jobs))
            if net.warm:
                stats = g66_train.step(net, opt, data, arm, True)
            else:
                stats = step(net, opt, data, arm, "split", anchor, arm)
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
            if i + 1 == PRE:
                save(root / "pre.pt", state)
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
    if sys.argv[1] == "prepare":
        prepare()
    else:
        train(sys.argv[1], int(sys.argv[2]))
