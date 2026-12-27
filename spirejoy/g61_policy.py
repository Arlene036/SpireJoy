"""Frozen partition and training ancestry. All starting weights come from this project."""

import json
from pathlib import Path

from g26_eval import identity
from g60_policy import END as FIRST
from g60_policy import hashes as earlier
from g60_policy import info as prior
from g60_policy import path as incoming
from g61_bank import BASE
from v8_collect import digest

START = 162700000
END = FIRST + 32
PLANS = ("victory", "ppo", "flat", "value")
TEST = [
    base + i
    for base in (163100000, 163300000, 163500000, 163700000)
    for i in range(250)
]


def parent(k):
    if k not in PLANS:
        raise ValueError(k)
    return "victory" if k == "victory" else "joint"


def path(k, i=END):
    return BASE / k / f"step{i}"


def hashes():
    h = earlier()
    for f in (
        "GRAPH61_PLAN.md",
        "g61_train.py",
        "g61_policy.py",
        "g61_bank.py",
        "g61_value.py",
        "g61_aux.py",
    ):
        h["code"][f] = digest(Path(f))
    return h


def info(k):
    root = BASE / k
    m = json.loads((root / "training.json").read_text())
    if (
        m["arm"] != k
        or m["prefix"] != prior(parent(k))["tensors"][str(FIRST)]
        or m["source"] != hashes()
        or m["history"] != digest(root / "train.jsonl")
        or m["steps"] != END - FIRST
        or m["weights"][str(FIRST)] != identity(incoming(parent(k)))
        or m["targets"]
        != (digest(BASE / "targets.npz") if k in ("value", "flat") else None)
    ):
        raise ValueError("unverified ancestry")
    for i in (FIRST, FIRST + 16, END):
        if (
            identity(path(k, i)) != m["weights"][str(i)]
            or digest(path(k, i) / "scratch.pt") != m["tensors"][str(i)]
        ):
            raise ValueError("changed weights")
    return m
