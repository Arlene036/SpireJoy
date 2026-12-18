"""Greedy evaluation of all five policies on a fresh set of common openings."""

import argparse
import json

import junction_trial
from axis_rollout import OPENINGS
from chord_extend import ROOT
from chord_fit import LABELS, validate
from horizon_collect import BINARY
from relay_cache import wait_for
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest
from weave_eval import collect as measure

DEV = range(97090000, 97090064)
POLICIES = ("instinct", "victory", "junction", *LABELS)
NAMES = {
    "rules": "Chord",
    "binary": "纯胜负 · 校准",
    "junction": "Junction",
    "victory": "纯胜负 · 未校准",
    "instinct": "原版 Instinct",
    "parent": "共同起点",
}


def weights(label):
    if label in LABELS:
        validate(label)
        return actor_files(ROOT / label)
    if label not in ("instinct", "victory", "junction", "parent"):
        raise ValueError("invalid arm")
    return junction_trial.weights(label)


def verify(label):
    paths = weights(label)
    loc = ROOT / ("eval-" + label)
    if (
        set(DEV).intersection(OPENINGS)
        or set(DEV).intersection(junction_trial.DEV)
        or json.loads((loc / "config.json").read_text())
        != ["eval", *map(digest, [BINARY, *paths]), list(DEV)]
        or {f.stem for f in loc.glob("*.gz")}
        != {f"{r}-{s}" for r in ROLES for s in DEV}
    ):
        raise ValueError("invalid development panel")
    return loc, paths


def menu_files():
    return {k: weights("chord" if k == "rules" else k)[-1] for k in NAMES}


def run(label, jobs, timeout):
    if label in LABELS:
        wait_for(ROOT / label / "summary.json", timeout)
    actor = weights(label)
    collect(
        ROOT / ("eval-" + label),
        actor[:2],
        DEV,
        "eval",
        jobs,
        actor=BINARY,
        draft=actor[2] if len(actor) == 3 else None,
    )
    verify(label)
    print("verified", label, flush=True)
    if label != "instinct":
        stats = measure(label, jobs, checker=verify, root=ROOT, dev=DEV)
        print("measured", label, stats["roles"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=POLICIES)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--timeout", type=int, default=0)
    args = cli.parse_args()
    run(args.arm, args.jobs, args.timeout)
