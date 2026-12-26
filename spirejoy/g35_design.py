"""Registered self-play comparison. Held-out openings never enter fitting."""

from pathlib import Path

PRE = Path("runs/g32/bridge/step64")
OUT = Path("runs/g35")
BASE = 125100000
STEPS = 64
ARMS = ("win", "early", "full", "dense", "focus")
TEST = [*range(125303000, 125303500), *range(125901000, 125901500)]
