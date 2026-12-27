"""Verified continuation from the project's random-initialization lineage."""

import json
from pathlib import Path

from g26_eval import identity
from g56_policy import SEED
from g57_play import info as prior
from g57_policy import hashes as earlier
from v8_collect import digest

BASE = Path("runs/g59")
FIRST = 128
END = 192
ARMS = ("victory", "strict", "course", "sustain")
START = 158100000
TEST = [b + i for b in (159100000, 159300000, 159500000, 159700000) for i in range(250)]


def parent(k):
    if k not in ARMS:
        raise ValueError(k)
    return "course" if k == "sustain" else k


def path(k, i=END):
    return BASE / k / f"step{i}"


def hashes():
    h = earlier()
    for f in (
        "g59_train.py",
        "g59_policy.py",
        "GRAPH59_PLAN.md",
        "joyrm/sustained59.py",
    ):
        h["code"][f] = digest(Path(f))
    return h


def info(k):
    m = json.loads((BASE / k / "training.json").read_text())
    prev = prior(parent(k))
    if (
        m["seed"] != SEED
        or m["arm"] != k
        or m["source"] != hashes()
        or m["steps"] != END - FIRST
        or m["prefix"] != prev["tensors"][str(FIRST)]
        or m["weights"][str(FIRST)] != prev["weights"][str(FIRST)]
        or m["history"] != digest(BASE / k / "train.jsonl")
    ):
        raise ValueError("mismatched PPO lineage")
    for i in (FIRST, (FIRST + END) // 2, END):
        if m["weights"][str(i)] != identity(path(k, i)) or m["tensors"][
            str(i)
        ] != digest(path(k, i) / "scratch.pt"):
            raise ValueError("artifact drift")
    return m
