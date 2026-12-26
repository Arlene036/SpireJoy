"""Common start, held-out blocks and independent arm names."""

from pathlib import Path

PRE = Path("runs/g32/bridge/step64")

OUT = Path("runs/g34")
BASE = 124100000
STEPS = 32
ARMS = ("win", "bridge", "horizon", "confirm", "single")
TEST = [*range(124303000, 124303500), *range(124901000, 124901500)]
