"""A matched-budget test of reproducibility weighting inside combat transfer."""

import sys
from pathlib import Path
from unittest.mock import patch

import g89_collect
import g90_train
import g95_collect
from g95_policy import Equal, Stable
from v8_collect import digest

BASE = Path("runs/g95")
NEW = ("equal", "full")
parent = g90_train.sources
configure = g90_train.configure


def sources():
    return {
        **parent(),
        **{
            k: digest(Path(k))
            for k in (
                "GRAPH95_PLAN.md",
                "g95_collect.py",
                "g95_train.py",
                "g95_policy.py",
                "g91_policy.py",
                "g92_policy.py",
                "g56_policy.py",
            )
        },
    }


def teacher(cmd, env, _):
    configure(cmd, env, "long")
    return cmd, env


def run(arm, workers):
    if arm not in NEW:
        raise ValueError(arm)
    with (
        patch.multiple(
            g90_train,
            Tutor=Stable if arm == "full" else Equal,
            configure=teacher,
            sources=sources,
            rollout=g95_collect.rollout,
        ),
        patch.object(g89_collect, "execute", g95_collect.execute),
    ):
        g90_train.run(arm, workers, BASE / arm)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
