"""All interventions use independent runs from our own joint policy."""

from pathlib import Path

PRE = Path("runs/g37/joint/step160")
OUT = Path("runs/g38")
ARMS = ("win", "joint", "warm", "rank", "course", "blend")
STEPS = 160
STARTS = 4
BASE = 128100000
TEST = [*range(128303000, 128303500), *range(128901000, 128901500)]
RETEST = [*range(128503000, 128503500), *range(128701000, 128701500)]


def temperature(arm, step):
    if arm in ("warm", "rank", "blend"):
        return 1 + 2 * min(1, max(0, (144 - step) / 64))
    return 1.0


def assisted(arm):
    return arm in ("course", "blend")


def ranking(arm):
    return arm in ("rank", "blend")
