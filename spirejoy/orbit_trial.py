"""Fixed autonomous evaluation after expanding anonymous option coverage."""

import argparse
from pathlib import Path

from reprise_expand import OPENINGS, validate
from reprise_trial import actors as previous
from soft_fit import actor_files, check
from v9_collect import ROLES, TEST, collect, read

ROOT = Path("runs/orbit")
DEV = range(96893000, 96893064)
OLD = ("instinct", "paired_win", "reprise")
POLICIES = (*OLD, "orbit_win", "orbit")


def validate_split():
    validate()
    if not OPENINGS.stop <= DEV.start < DEV.stop <= TEST.start:
        raise ValueError("overlap with training or sealed test")


def actors(label):
    if label in OLD:
        return previous(label)
    if label not in POLICIES:
        raise ValueError(label)
    from orbit_fit import validated

    validated(label)
    return actor_files(ROOT / label)


def evaluate(label, jobs):
    validate_split()
    files = actors(label)
    folder = ROOT / ("eval-" + label)
    collect(
        folder,
        files[:2],
        DEV,
        "eval",
        jobs,
        draft=files[2] if len(files) == 3 else None,
    )
    check(folder, files, DEV, "eval")
    for k in ROLES:
        for s in DEV:
            (g,) = read(folder / f"{k}-{s}.gz")
            if "fork" in g:
                raise ValueError("intervention in autonomous evaluation")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("labels", nargs="+", choices=POLICIES)
    cli.add_argument("--jobs", type=int, default=6)
    a = cli.parse_args()
    for label in a.labels:
        print("Begin", label, flush=True)
        evaluate(label, a.jobs)
