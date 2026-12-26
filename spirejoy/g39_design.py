"""Continue self-play from the same two-stage parent."""

import g39_bank

OUT = g39_bank.OUT
PRE = g39_bank.PARENT

ARMS = ("win", "course", "guard", "boss", "tokens")
BASE = 129100000
STEPS = 128
STARTS = 4
TEST = [*range(129303000, 129303500), *range(129901000, 129901500)]
RETEST = [*range(129503000, 129503500), *range(129701000, 129701500)]
N_BOSS = 2
TRIALS = 6


def assisted(arm):
    return arm != "win"


def weight(arm, step):
    return min(1, max(0, (STEPS - 16 - step) / 48)) if assisted(arm) else 0.0
