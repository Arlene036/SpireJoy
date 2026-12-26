"""Shared schedules for continuation training and fresh A10 measurement."""

ARMS = ("win", "base", "joint", "combat")
STEPS = 96
STARTS = 4
BASE = 132100000
TRIALS = 6
TEST = [s + i for s in (132303000, 132901000, 132503000, 132701000) for i in range(250)]


def practice(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return arm in ("joint", "combat")


def private(name):
    return name.startswith(("base.blocks.1.", "base.norm.", "base.head_combat."))
