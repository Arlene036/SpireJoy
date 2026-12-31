"""Hold batches 65–128 fixed and change only the first 64 batches to pure W."""

import sys
from pathlib import Path
from unittest.mock import patch

import g86_warm
import g90_train
import g92_train
from v8_collect import digest

BASE = Path("runs/g115/bridge")
original = g92_train.sources


def sources(k):
    if k != "practice":
        raise ValueError("unexpected control")
    return original(k) | {"g115_bridge.py": digest(Path(__file__))}


def train(n):
    with (
        patch.multiple(g92_train, BASE=BASE, sources=sources),
        patch.multiple(
            g90_train,
            folder=lambda _: g86_warm.folder(True),
            resume=lambda _: g86_warm.resume(True),
        ),
    ):
        g92_train.run("practice", n)


if __name__ == "__main__":
    train(int(sys.argv[1]))
