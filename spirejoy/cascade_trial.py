"""Fresh matched openings for the within-turn credit experiment."""

import argparse
from pathlib import Path

from compass_trial import DEV as PREVIOUS
from compass_trial import actors as existing
from soft_fit import actor_files, check
from soft_trial import BLOCKS, CAL, EVAL, FRESH, PANEL, PROBE, STARTS, TEST
from switch_trial import PANEL_NEW, TRAIN
from tempo_trial import FRESH_EVAL, NATURAL
from v9_collect import ROLES, collect, read

ROOT = Path("runs/cascade")
DEV = range(96880000, 96880096)
BASIS = ("instinct", "win", "compass")
POLICIES = (*BASIS, "cascade")


def validate_split():
    if set(DEV).intersection(
        set().union(
            *BLOCKS,
            CAL,
            EVAL,
            FRESH,
            PANEL,
            PROBE,
            STARTS,
            TEST,
            PANEL_NEW,
            TRAIN,
            NATURAL,
            FRESH_EVAL,
            PREVIOUS,
        )
    ):
        raise ValueError("previously used opening")


def actors(label):
    if label in BASIS:
        return existing("rules" if label == "compass" else label)
    if label != "cascade":
        raise ValueError(label)
    from cascade_fit import validated

    validated(label)
    return actor_files(ROOT / label)


def evaluate(label, jobs):
    validate_split()
    files = actors(label)
    path = ROOT / ("eval-" + label)
    collect(
        path, files[:2], DEV, "eval", jobs, draft=files[2] if len(files) == 3 else None
    )
    check(path, files, DEV, "eval")
    for k in ROLES:
        for s in DEV:
            (g,) = read(path / f"{k}-{s}.gz")
            if "fork" in g:
                raise ValueError("non-autonomous trajectory")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+", choices=POLICIES)
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    for label in args.labels:
        print("Begin", label, flush=True)
        evaluate(label, args.jobs)
