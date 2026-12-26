"""A controlled second stage, starting immediately after joy-only training."""

from pathlib import Path

PRE = Path("runs/g35/fresh/step64")
OUT = Path("runs/g36")
BASE = 126100000
STEPS = 96
ARMS = ("win", "joint", "battle", "repeat", "list")
TEST = [*range(126303000, 126303500), *range(126901000, 126901500)]
RETEST = [*range(126503000, 126503500), *range(126701000, 126701500)]
