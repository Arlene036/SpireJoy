"""Exploratory objective. Preserve the mean advantage of each boss outcome."""

from pathlib import Path
from unittest.mock import patch

import numpy as np

import g122_play as play
import g122_train as fit
from v8_collect import digest

ROOT = play.BASE / "centered"
OUT = Path("results/graph122-focus.json")
base = fit.origin
standard = fit.rewards


def folder(a):
    if a.arm in ("sequence", "joint"):
        return ROOT / a.arm / "step204"
    return play.folder(a)


def origin():
    return base() | {
        str(p): digest(p) for p in (Path(__file__), Path("GRAPH122_FOCUS.md"))
    }


def rewards(trials):
    adv = standard(trials)
    passed = np.array([t["clear"] == 1 for t in trials])
    if passed.sum() > 1:
        joy = np.array([t["joy"] for t in trials])[passed]
        if not np.isfinite(joy).all() or joy.min() < 0 or joy.max() > 1.0000001:
            raise ValueError("bad fight score")
        adv[passed] += 2.25 * (joy - joy.mean()) * len(adv) / (len(adv) - 1)
    return adv


def binding():
    return patch.multiple(
        fit,
        CAL=ROOT / "gains.json",
        OUT=OUT,
        folder=folder,
        origin=origin,
        rewards=rewards,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with binding():
        fit.train()
