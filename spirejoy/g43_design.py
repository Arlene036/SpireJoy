"""Matched ranking and PPO arms with independent train and test openings."""

from pathlib import Path

from g40_restart import NEW
from g42_eval import POLICIES as PREVIOUS

OUT = Path("runs/g43")
STARTS, STEPS, BASE = 4, 128, 133100000
TEST = [s + i for s in (133303000, 133901000, 133503000, 133701000) for i in range(250)]
ARMS = ("strict", "rank", "practice", "combine", "victory")
RANK = 0.06
PRE = PREVIOUS["joint42"]
JOY = NEW["joy40"]
POLICIES = {
    "random43": NEW["random40"],
    "joy43": JOY,
    "parent43": PRE,
    **{a + "43": OUT / a / f"step{STEPS}" for a in ARMS},
}


def parent(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return JOY if arm in ("strict", "rank") else PRE


def assisted(arm):
    return arm in ("practice", "combine")


def multiplier(arm):
    return RANK if arm in ("rank", "combine") else 0.0
