"""Check held isolation, matched PPO budgets, archived targets and tensor ancestry."""

import json
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import fmean

import torch

from g26_eval import encode, identity
from g76_train import read_net
from g117_proof import validate as prior
from g117_train import PARENT, origins, training_digest
from g118_bank import BASE, TEST, jobs
from g118_effects import counts
from g118_train import EXPERIMENTS, PRIVATE, REPEAT, STEPS, Trainer, source
from v8_collect import digest

OUT = Path("results/graph118-training.json")


def readlogs(p):
    return list(map(json.loads, p.read_text().splitlines()))


def check_online(logs, blocked, parent):
    ref = readlogs(Path("runs/g117/imitate/train.jsonl"))
    stage = BASE / "joint"
    meta = json.loads((stage / "complete.json").read_text())
    if (
        meta["source"] != origins() | source()
        or meta["scale"]
        or meta["trials"] != training_digest()
        or meta["tensor"] != digest(stage / "step200/scratch.pt")
        or meta["weights"] != identity(stage / "step200")
        or meta["groups"] != parent["groups"]
        or meta["teacher_error"] != parent["teacher_error"]
        or meta["log"] != digest(stage / "train.jsonl")
    ):
        raise ValueError("different source or replay budget")
    totals = Counter()
    steps = Counter()
    by_phase = {}
    for row, old in zip(logs, ref, strict=True):
        tr = row["transfer"]
        if (
            row["paired"] != old["paired"]
            or {r[1] for r in row["paired"]} & blocked
            or not 0 <= row["maxerr"] < 5e-4
            or row["step"] != old["step"]
            or row["steps"] != old["steps"]
            or row["rule"] != old["rule"]
            or len(tr["conditional"]) != 48
            or tr["updates"] != 96
            or tr["copies"]["mismatch"]
            or row["sweeps"] + row["fixed_forks"]
            != sum(v["menus"] for v in row["all_forks"].values())
        ):
            raise ValueError("mismatched PPO")
        steps.update(
            ppo=row["steps"], online=len(tr["conditional"]), offline=tr["updates"]
        )
        for group, v in row["all_forks"].items():
            prefix = [x[4] for x in row["paired"] if x[0] + "/" + x[3] == group]
            if not prefix or min(prefix) < 0 or bool(min(prefix)) != bool(max(prefix)):
                raise ValueError("mixed entry points")
            mode = "resumed" if min(prefix) else "fresh"
            by_phase.setdefault(group + "/" + mode, Counter()).update(v)
            totals.update(v)
    if (
        logs[0]["source"] != identity(PARENT)
        or logs[0]["all_forks"] != ref[0]["all_forks"]
    ):
        raise ValueError("different starting trajectory")
    return {
        **steps,
        "branches": totals,
        "by_phase": by_phase,
        "maxerr": max(v["maxerr"] for v in logs),
        "starts": parent["starts"],
    }


def validate():
    torch.set_num_threads(1)
    ctrl = prior()["training"]["imitate"]
    hold = {t[1] for t in jobs("hold")}
    train = {t[1] for t in jobs("train")}
    if hold & train or (hold | train) & set(TEST):
        raise ValueError("crossed data split")
    data = {
        "source": source(),
        "parent": identity(PARENT),
        "coverage": {k: counts(k) for k in ("train", "hold")},
        "actors": {},
    }
    init = read_net(PARENT).state_dict()
    data["actors"]["imitate"] = {
        k: ctrl[k] for k in ("starts", "branches", "ppo", "offline", "online", "maxerr")
    }
    for k in EXPERIMENTS:
        home = BASE / k
        final = home / "step200"
        meta = json.loads((home / "draft.json").read_text())
        state = read_net(final).state_dict()
        changed = sorted(t for t in state if not torch.equal(state[t], init[t]))
        if (
            meta["source"] != source()
            or meta["tensor"] != digest(final / "scratch.pt")
            or meta["weights"] != identity(final)
            or meta["logs"] != digest(home / "train.jsonl")
            or meta["changed"] != changed
            or meta["name"] != k
            or not 0 <= meta["error"] < 5e-4
            or not changed
            or (k != "joint" and not all(t.startswith(PRIVATE) for t in changed))
            or (
                k == "joint"
                and not all(
                    any(t.startswith(key) for t in changed)
                    for key in ("base.blocks.0.", "base.blocks.1.", "build.")
                )
            )
        ):
            raise ValueError("unexpected learned parameters")
        logs = readlogs(home / "train.jsonl")
        if k == "joint":
            meta["online_training"] = check_online(logs, set(TEST) | hold, ctrl)
            logs = [z["transfer"]["draft118"] for z in logs]
        audit = Trainer(k)
        if meta["tau"] != audit.tau or len(logs) != REPEAT:
            raise ValueError("target drift")
        for i, (x, items) in enumerate(zip(logs, audit.groups, strict=True)):
            if (
                x["index"] != i
                or not isfinite(x["kl"])
                or x["steps"] != STEPS
                or x["openings"] != [[r["opening"] for r in b] for b in items]
            ):
                raise ValueError("unmatched order")
        data["actors"][k] = {
            **meta,
            "steps": STEPS * len(logs),
            "samples": sum(len(g) for v in logs for g in v["openings"]),
            "first4": fmean(v["kl"] for v in logs[:4]),
            "last4": fmean(v["kl"] for v in logs[-4:]),
        }
    return data


if __name__ == "__main__":
    data = validate()
    OUT.write_text(encode(data) + "\n")
    for k in EXPERIMENTS:
        a = data["actors"][k]
        print(k, a["steps"], a["first4"], a["last4"], a["error"])
