"""Train a wider search teacher with and without filtering lost fights."""

import sys
from pathlib import Path
from unittest.mock import patch

import g90_train
from g92_policy import Practice
from g94_policy import AllFights
from g94_width import widen
from v8_collect import digest

BASE = Path("runs/g94")
NEW = ("wide", "full")
parent = g90_train.sources
configure = g90_train.configure


def sources():
    files = [
        "GRAPH94_PLAN.md",
        "g94_train.py",
        "g94_width.py",
        "g94_policy.py",
        "g92_policy.py",
        "g91_policy.py",
    ]
    return {**parent(), **{p: digest(Path(p)) for p in files}}


def teacher(cmd, env, _):
    configure(cmd, env, "long")
    widen(env)
    return cmd, env


def run(arm, workers):
    if arm not in NEW:
        raise ValueError(arm)
    with patch.multiple(
        g90_train,
        Tutor=AllFights if arm == "full" else Practice,
        configure=teacher,
        sources=sources,
    ):
        g90_train.run(arm, workers, BASE / arm)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
