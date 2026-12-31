"""Run both 64-batch checkpoints under the same inference settings as their successors."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g110_play as suite
from g26_eval import HEROES, encode, identity
from g65_panel import paired
from g98_stages import PATHS
from g110_eval import file
from g110_eval import read as matched
from v8_collect import digest

LABELS = {"joy64": "practice", "win64": "binary"}
ARMS = {k: suite.ARMS[v] for k, v in LABELS.items()}


def settings(k, h, s, audit=True):
    with patch.object(suite, "folder", return_value=PATHS[k]):
        return suite.settings(LABELS[k], h, s, audit)


def stamp(k):
    with patch.object(suite, "folder", return_value=PATHS[k]):
        src = suite.stamp(LABELS[k])
    return dict(src, key=k, script=digest(Path(__file__)), weights=identity(PATHS[k]))


def binding():
    return patch.multiple(
        runner,
        BASE=suite.BASE,
        ARMS=ARMS,
        TEST=suite.TEST,
        settings=settings,
        stamp=stamp,
    )


def read(k):
    with binding():
        return runner.read(k)


def checkpoints():
    return {k: (*settings(k, "Silent", suite.TEST[0], False), read(k)) for k in ARMS}


def report():
    from g91_report import describe
    from g98_report import extra

    if identity(PATHS["start"]) != identity(PATHS["win64"]):
        raise ValueError("initial control changed")
    rows = {k: read(k) for k in ARMS} | {k: matched(k) for k in LABELS.values()}
    info = {
        "files": {k: digest(file(k)) for k in rows},
        "actors": {k: stamp(k) for k in ARMS},
    }
    for h in HEROES:
        stats = {k: [extra(x) for x in v[h]] for k, v in rows.items()}
        info[h] = {
            "cells": {k: describe(v[h], stats[k]) for k, v in rows.items()},
            "paired": {
                a + "-" + b: {
                    t: paired(
                        [x[t] - y[t] for x, y in zip(stats[a], stats[b], strict=True)]
                    )
                    for t in ("act1", "act2", "won", "complete_j", "joy_win")
                }
                for a, b in [
                    ("joy64", "win64"),
                    ("practice", "joy64"),
                    ("binary", "win64"),
                ]
            },
        }
    return info


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in ARMS:
            runner.play(k, int(sys.argv[1]))
    Path("results/graph110-stages.json").write_text(encode(report()) + "\n")
