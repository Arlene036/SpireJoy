"""Fresh autonomous panel. Only the terminal objective differs across PPO arms."""

import argparse
from pathlib import Path

from accord_trial import DEV as PRIOR
from accord_trial import actors as existing
from cascade_trial import DEV as CASCADE
from compass_trial import DEV as COMPASS
from soft_fit import actor_files, check
from soft_trial import BLOCKS, CAL, EVAL, FRESH, PANEL, PROBE, STARTS, TEST
from switch_trial import PANEL_NEW, TRAIN
from tempo_trial import FRESH_EVAL, NATURAL
from v9_collect import ROLES, collect, read

ROOT = Path("runs/reprise")
DEV = range(96891000, 96891064)
BASIS = ("instinct", "paired_win", "accord")
POLICIES = (*BASIS, "reprise")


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
            COMPASS,
            CASCADE,
            PRIOR,
        )
    ):
        raise ValueError("previously used opening")


def actors(label):
    if label in BASIS:
        return existing(label)
    if label != "reprise":
        raise ValueError(label)
    from reprise_fit import validated

    validated()
    return actor_files(ROOT / label)


def evaluate(label, jobs):
    validate_split()
    files = actors(label)
    dest = ROOT / ("eval-" + label)
    collect(
        dest, files[:2], DEV, "eval", jobs, draft=files[2] if len(files) == 3 else None
    )
    check(dest, files, DEV, "eval")
    for role in ROLES:
        for s in DEV:
            (g,) = read(dest / f"{role}-{s}.gz")
            if "fork" in g:
                raise ValueError("intervention in autonomous evaluation")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("labels", nargs="+", choices=POLICIES)
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    for label in args.labels:
        print("Begin", label, flush=True)
        evaluate(label, args.jobs)
