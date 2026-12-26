"""Self-play only. Second stage continuation, matched opening and suffix budgets."""

import g40_bank

PRE = g40_bank.PARENT
OUT = g40_bank.OUT

ARMS = ("win", "course", "flat", "fork", "late")
BASE = 130100000
STEPS = 96
STARTS = 4
TEST = [*range(130303000, 130303500), *range(130901000, 130901500)]
RETEST = [*range(130503000, 130503500), *range(130701000, 130701500)]
N_BOSS = 1
TRIALS = 6
HOLD = 16
CE = 0.04
SUFFIX = 0.5


def assisted(arm):
    return arm != "win"


def weight(arm, step):
    return min(1, max(0, (STEPS - 16 - step) / 32)) if assisted(arm) else 0.0
