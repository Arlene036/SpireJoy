"""Matched secondary training intervention. Drop only the auxiliary ordering penalty."""

import sys
from pathlib import Path
from unittest.mock import patch

import g89_policy
import g116_train
from v8_collect import digest

ROOT = g116_train.BASE / "ablation"
original = g116_train.sources


def sources(k):
    return original(k) | {
        p: digest(Path(p)) for p in ("g116_ablation.py", "GRAPH116_STOP.md")
    }


def train(n):
    with (
        patch.multiple(g116_train, BASE=ROOT, sources=sources),
        patch.object(g89_policy, "order_loss", lambda net, items: None),
    ):
        g116_train.run("control", n)


if __name__ == "__main__":
    train(int(sys.argv[1]))
