"""Fresh autonomous panel for the Duet experiment and the Orbit interaction check."""

import argparse
from pathlib import Path

from orbit_cross import CROSS, views
from orbit_trial import DEV as PREVIOUS
from orbit_trial import actors as previous
from orbit_trial import validate_split as check_prior
from soft_fit import actor_files, check
from v9_collect import ROLES, TEST, collect, read

ROOT = Path("runs/duet")
DEV = range(96894000, 96894064)
NEW = ("duet_win", "duet")
POLICIES = ("instinct", *CROSS, *NEW)


def validate_split():
    check_prior()
    if not PREVIOUS.stop <= DEV.start < DEV.stop <= TEST.start:
        raise ValueError("overlapping panels")


def actors(label):
    if label in NEW:
        from duet_fit import validated

        validated(label)
        return actor_files(ROOT / label)
    if label == "instinct":
        return previous(label)
    return views(CROSS[label], {arm: previous(arm) for arm in set(CROSS[label])})


def evaluate(label, jobs):
    validate_split()
    files = actors(label)
    dest = ROOT / ("eval-" + label)
    collect(
        dest, files[:2], DEV, "eval", jobs, draft=files[2] if len(files) == 3 else None
    )
    check(dest, files, DEV, "eval")
    for role in ROLES:
        for opening in DEV:
            (g,) = read(dest / f"{role}-{opening}.gz")
            if "fork" in g:
                raise ValueError("unexpected intervention")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("labels", choices=POLICIES, nargs="+")
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    for tag in args.labels:
        print("Start", tag, flush=True)
        evaluate(tag, args.jobs)
