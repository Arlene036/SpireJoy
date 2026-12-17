"""Independent natural rollouts, one random all-action fork and a sealed evaluation split."""

import argparse
from pathlib import Path

from soft_fit import actor_files, check
from soft_trial import BLOCKS, CAL, EVAL, FRESH, PANEL, PROBE, STARTS, TEST
from switch_trial import PANEL_NEW, TRAIN, exports
from v9_collect import ROLES, collect, read

ROOT = Path("runs/tempo")
NATURAL = range(96850000, 96850032)
FRESH_EVAL = range(96860000, 96860048)
ARMS = ("win", "pulse", "tempo")
POLICIES = ("instinct", "start", "relay", *ARMS)


def validate_split():
    used = set().union(
        *BLOCKS, CAL, EVAL, FRESH, PANEL, PROBE, STARTS, TEST, PANEL_NEW, TRAIN
    )
    if len(set(NATURAL).union(FRESH_EVAL)) != len(NATURAL) + len(
        FRESH_EVAL
    ) or used.intersection(set(NATURAL).union(FRESH_EVAL)):
        raise ValueError("reused game seeds")


def actors(label):
    if label in ARMS:
        from tempo_fit import validated

        validated(label)
        return actor_files(ROOT / label)
    return exports("start" if label == "collect" else label)


def run(label, jobs):
    validate_split()
    gather = label == "collect"
    mode = "sweep" if gather else "eval"
    folder = ROOT / ("new" if gather else "eval-" + label)
    seeds = NATURAL if gather else FRESH_EVAL
    paths = actors(label)
    collect(
        folder,
        paths[:2],
        seeds,
        mode,
        jobs,
        draft=paths[2] if len(paths) == 3 else None,
    )
    check(folder, paths, seeds, mode)
    for role in ROLES:
        for s in seeds:
            main, *branches = read(folder / f"{role}-{s}.gz")
            if "fork" in main or not gather and branches:
                raise ValueError("intervention on a natural trajectory")
            if gather and main["picks"]:
                i, act, _, _, n = branches[0]["fork"]
                if [b["fork"] for b in branches] != [
                    [i, act, 0, a, n] for a in range(n)
                ]:
                    raise ValueError("missing legal option")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label", choices=["collect", *POLICIES])
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    run(args.label, args.jobs)
