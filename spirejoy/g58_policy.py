"""Scratch experiments with independently switchable private auxiliary gradients."""

from pathlib import Path

from g57_policy import hashes as parent
from v8_collect import digest

BASE = Path("runs/g58")
# Whether to distill combat, and the optional draft fitting target.
ARMS = {
    "private": (True, None),
    "rank": (False, "return"),
    "combined": (True, "return"),
    "flat": (True, "uniform"),
}


def path(arm, step):
    return BASE / arm / f"step{step}"


def hashes():
    h = parent()
    for f in ("g58_train.py", "g58_policy.py", "GRAPH58_PLAN.md"):
        h["code"][f] = digest(Path(f))
    return h
