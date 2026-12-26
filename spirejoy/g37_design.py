"""Scratch 37. Training, evaluation and matched challenge ranges are disjoint."""

from pathlib import Path

PRE = Path("runs/g36/joint/step96")
OUT = Path("runs/g37")
ARMS = ("win", "joint", "drill", "course")
BASE = 127100000
STEPS = 160
STARTS = 4
TEST = [*range(127303000, 127303500), *range(127901000, 127901500)]
RETEST = [*range(127503000, 127503500), *range(127701000, 127701500)]
