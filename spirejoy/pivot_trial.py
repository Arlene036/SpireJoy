"""Matched policy comparisons on a new, untouched development panel."""

import argparse

from duet_trial import DEV as PREVIOUS
from duet_trial import actors as previous
from duet_trial import validate_split as check_prior
from pivot_extend import ROOT
from soft_fit import actor_files, check
from v9_collect import ROLES, TEST, collect, read

DEV = range(96895000, 96895064)
NEW = ("pivot_win", "pivot")
FIXED = ("fixed_win", "fixed")
POLICIES = ("instinct", "duet_win", "duet", *FIXED, *NEW)


def validate_split():
    check_prior()
    if not PREVIOUS.stop <= DEV.start < DEV.stop <= TEST.start:
        raise ValueError("overlapping panels")


def actors(label):
    if label in (*NEW, *FIXED):
        from pivot_fit import validated

        validated(label)
        return actor_files(ROOT / label)
    if label not in POLICIES:
        raise ValueError(label)
    return previous(label)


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
