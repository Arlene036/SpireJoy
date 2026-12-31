"""Repeat the training interventions on independent matched simulator streams."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g113_bank as bank
from g26_eval import HEROES
from v8_collect import digest

BASE = Path("runs/g114")
TEST = [b + i for b in (276100000, 276300000, 276500000, 276700000) for i in range(250)]
STREAM = 114062793
execute = bank.execute
key = bank.key


def rerun(c, e):
    if "SPIRE_FORK53" in e:
        e = dict(e, SPIRE_STREAM=str(STREAM))
    return execute(c, e)


def stamp(split):
    if split != "train":
        raise ValueError("training split only")
    return dict(key(split), extra=STREAM, script=digest(Path(__file__)))


def data(workers=None):
    original = list(bank.data("train"))
    with patch.multiple(bank, BASE=BASE, execute=rerun, key=stamp):
        replay = list(bank.data("train", workers))
    changed = set()
    for (h, s, m, y), (a, b, n, v) in zip(original, replay, strict=True):
        if (
            (h, s) != (a, b)
            or s in TEST
            or m.keys() != n.keys()
            or any(not np.array_equal(m[k], n[k]) for k in m)
        ):
            raise ValueError("unmatched training interventions")
        if not np.array_equal(y, v):
            changed.add(h)
        yield h, s, m, np.concatenate((y, v))
    if changed != set(HEROES):
        raise ValueError("no independent variation")


if __name__ == "__main__":
    rows = list(data(int(sys.argv[1])))
    print(len(rows), sum(x.shape[1] * x.shape[0] for *_, x in rows))
