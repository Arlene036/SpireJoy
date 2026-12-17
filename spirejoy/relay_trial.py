"""Fresh paired openings for the two-step and crossover objectives."""

import argparse
import json

from axis_rollout import OPENINGS, actors
from horizon_collect import BINARY
from loom_trial import DEV as OLD
from pivot_trial import actors as original
from prism_collect import DEV as FIRST
from prism_collect import TRAIN
from relay_cache import ROOT, wait_for
from relay_fit import ARMS, FIT, validate
from soft_fit import actor_files
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest

DEV = range(97070000, 97070064)
PARENTS = {"parent": "binary", "prev_rule": "span"}
CONTROLS = ("instinct", *PARENTS)
POLICIES = (*CONTROLS, *ARMS)


def weights(k):
    if not set(DEV).isdisjoint((*FIRST, *OLD, *TRAIN, *OPENINGS, *PANEL, *CAL, *TEST)):
        raise ValueError("overlapping evaluation")
    if k == "instinct":
        return original("instinct")
    if k in PARENTS:
        return actors(PARENTS[k])
    if k not in ARMS:
        raise ValueError("unknown policy")
    validate(k)
    return actor_files(FIT / k)


def verify(label):
    files = weights(label)
    folder = ROOT / ("eval-" + label)
    expected = ["eval", *map(digest, [BINARY, *files]), list(DEV)]
    if json.loads((folder / "config.json").read_text()) != expected or {
        p.stem for p in folder.glob("*.gz")
    } != {f"{r}-{s}" for r in ROLES for s in DEV}:
        raise ValueError("wrong cohort or incomplete evaluation")
    return folder, files


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arms", nargs="+", choices=POLICIES)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--timeout", type=int, default=0)
    a = cli.parse_args()
    for k in a.arms:
        if k in ARMS:
            wait_for(FIT / k / "summary.json", a.timeout)
        files = weights(k)
        collect(
            ROOT / ("eval-" + k),
            files[:2],
            DEV,
            "eval",
            a.jobs,
            actor=BINARY,
            draft=files[2] if len(files) == 3 else None,
        )
        verify(k)
        print("verified", k, flush=True)
