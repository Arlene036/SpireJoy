"""Experiment manifest for the combat credit × sampling temperature factorial."""

import json
from pathlib import Path

from g26_eval import identity
from g56_policy import SEED
from g59_policy import END as FIRST
from g59_policy import hashes as earlier
from g59_policy import info as prior
from g59_policy import path as source
from g60_mix import BIN
from g60_pilot import TEMP
from v8_collect import digest

BASE = Path("runs/g60")
START = 160100000
END = FIRST + 40
TEST = [b + i for b in (161100000, 161300000, 161500000, 161700000) for i in range(250)]
PLANS = {
    "victory": ("unit", 0.0),
    "course": ("unit", 0.0),
    "local": ("unit", 0.25),
    "temp": ("all", 0.0),
    "joint": ("all", 0.25),
}


def parent(k):
    if k not in PLANS:
        raise ValueError(k)
    return "victory" if k == "victory" else "course"


def path(k, i=END):
    return BASE / k / f"step{i}"


def hashes():
    h = earlier()
    h["sampler"] = digest(BIN)
    for f in (
        "g60_train.py",
        "g60_policy.py",
        "g60_mix.py",
        "g60_pilot.py",
        "g60_rows.py",
        "g60_ppo.py",
        "GRAPH60_PLAN.md",
        "joyrm/combat60.py",
    ):
        h["code"][f] = digest(Path(f))
    return h


def info(k):
    root = BASE / k
    m = json.loads((root / "training.json").read_text())
    prev = prior(parent(k))
    if (
        m["seed"] != SEED
        or m["arm"] != k
        or m["source"] != hashes()
        or m["temperatures"] != list(TEMP[PLANS[k][0]])
        or m["credit"] != PLANS[k][1]
        or m["steps"] != END - FIRST
        or m["prefix"] != prev["tensors"][str(FIRST)]
        or m["weights"][str(FIRST)] != identity(source(parent(k)))
        or m["history"] != digest(root / "train.jsonl")
    ):
        raise ValueError("unverified continuation")
    for step in (FIRST, (FIRST + END) // 2, END):
        f = path(k, step)
        if m["weights"][str(step)] != identity(f) or m["tensors"][str(step)] != digest(
            f / "scratch.pt"
        ):
            raise ValueError("policy drift")
    return m
