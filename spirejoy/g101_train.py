"""Continue joint training with a new allocation of combat search trials."""

import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import g97_joint as parent
from g92_policy import Practice
from g98_play import navdir
from g98_train import verify_counts
from g101_play import BASE, NEW, TEST, configure, route
from g101_runner import BIN
from v8_collect import digest

original_sources = parent.sources


def nav(_):
    return navdir("fixed")


def sources(k):
    with patch.object(parent, "navdir", nav):
        files = original_sources(k)
    names = [
        "GRAPH101_PLAN.md",
        "g101_train.py",
        "g101_runner.py",
        "g101_screen.py",
        "g101_play.py",
        "g98_train.py",
        "g98_play.py",
        "g98_runner.py",
        "g84_policy.py",
        "g89_policy.py",
        "g92_policy.py",
        BIN,
        nav(k) / "training.json",
    ]
    return files | {str(p): digest(Path(p)) for p in names}


def run(k, n):
    if k not in NEW:
        raise ValueError(k)

    class Tutor(Practice):
        def learn(self, data, i):
            t = super().learn(data, i)
            counts = Counter()
            for _, seq in data:
                for r in seq:
                    counts.update(verify_counts(r, True))
            return dict(t, copies=counts)

    with (
        patch.multiple(
            parent,
            BASE=BASE,
            TEST=TEST,
            NEW=NEW,
            route=route,
            configure=configure,
            Practice=Tutor,
            sources=sources,
            navdir=nav,
        ),
    ):
        parent.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
