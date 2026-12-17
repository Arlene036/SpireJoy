"""Replay identical menus and policy streams with an alternate suffix actor."""

import argparse
from pathlib import Path

from soft_fit import ROOT as SOFT
from soft_fit import STARTS, actor_files, check, validated
from v9_collect import PARENT, ROLES, collect, read, train_starts, weights
from vector_pilot import SOURCE

ROOT = Path("runs/switch")
ALT = SOFT / "soft_win"
TRAIN = train_starts(0, 0)


def files():
    validated("soft_win")
    if set(TRAIN) & set(STARTS):
        raise ValueError("overlap with alternate actor training")
    return [*weights(PARENT), *actor_files(ALT)]


def audit_prefix(mode):
    out = ROOT / mode
    check(out, files(), TRAIN, mode)
    expected = list(range(4)) if mode == "train" else [4, 5]
    for role in ROLES:
        for start in TRAIN:
            file = f"{role}-{start}.gz"
            main, *runs = read(SOURCE / file)
            new, *other = read(out / file)
            if new != main:
                raise ValueError("natural path changed")
            need = [
                [i, act, rep, a, n]
                for g in runs
                for i, act, old, action, n in [g["fork"]]
                if old == action == 0
                for rep in expected
                for a in range(n)
            ]
            if [g["fork"] for g in other] != need:
                raise ValueError("different intervention schedule")


def gather(mode, jobs):
    paths = files()
    collect(ROOT / mode, paths[:2], TRAIN, mode, jobs, after=paths[2:])
    audit_prefix(mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "confirm"])
    p.add_argument("--jobs", type=int, default=8)
    args = p.parse_args()
    gather(args.mode, args.jobs)
