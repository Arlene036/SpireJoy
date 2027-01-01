"""Refit exactly the same PPO update, randomizing only training search probes."""

from pathlib import Path
from unittest.mock import patch

import g122_play as play
import g122_salt as salt
import g122_train as fit
from v8_collect import digest

ROOT = play.BASE / "random"
OUT = Path("results/graph122-varied.json")
base = fit.origin


def folder(a):
    if a.arm in ("sequence", "joint"):
        return ROOT / a.arm / "step204"
    return play.folder(a)


def origin():
    return base() | {
        str(p): digest(p)
        for p in (Path(__file__), Path("g122_salt.py"), Path("GRAPH122_SALT.md"))
    }


def binding():
    return patch.multiple(
        fit,
        ROOT=salt.ROOT,
        CAL=ROOT / "gains.json",
        OUT=OUT,
        folder=folder,
        origin=origin,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with salt.switch(), binding():
        fit.train()
