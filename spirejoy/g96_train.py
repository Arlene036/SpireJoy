"""Isolate ordering. All PPO, practice and graph settings are shared."""

import sys
from pathlib import Path
from unittest.mock import patch

import g90_train
from g89_policy import joint
from g92_policy import Practice
from g96_play import BASE
from g96_schedule import CACHE, INFO, planfile, planned
from v8_collect import digest

parent = g90_train.sources


def sources(k):
    paths = [
        "GRAPH96_PLAN.md",
        "g92_policy.py",
        "g91_policy.py",
        "g96_reach.py",
        "g96_schedule.py",
        "g96_train.py",
        str(INFO),
        str(CACHE),
        str(planfile(k)),
    ]
    return {**parent(), **{p: digest(Path(p)) for p in paths}}


def logged(net, opt, data, *rest):
    stats = joint(net, opt, data, *rest)
    stats["roots96"] = [
        {
            k: m[k]
            for k in (
                "hero",
                "opening",
                "kind",
                "restart",
                "won",
                "raw",
                "fork_wins",
                "fork_varies",
            )
        }
        for m, _ in data
    ]
    return stats


def run(k, n):
    configure = g90_train.configure
    with patch.multiple(
        g90_train,
        Tutor=Practice,
        joint=logged,
        configure=lambda c, e, _: configure(c, e, "long"),
        curriculum=lambda: planned(k),
        FROZEN=planfile(k),
        sources=lambda: sources(k),
    ):
        g90_train.run(k, n, BASE / k)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
