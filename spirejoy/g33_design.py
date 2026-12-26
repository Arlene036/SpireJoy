"""Fixed settings for the independent action ranking comparison."""

from pathlib import Path

OUT = Path("runs/g33")
PRE = Path("runs/g32/bridge/step64")
ARMS = ("win", "ppo", "smooth", "rank", "dual")
BASE = 123100000
STEPS = 48
TEST = [*range(123303000, 123303500), *range(123901000, 123901500)]
SUBSET = TEST[:96] + TEST[500:596]
FIXED = range(123020000, 123020128)
