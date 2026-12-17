"""Unseen autonomous development openings shared across all arms."""

import argparse
import json
from pathlib import Path

from horizon_collect import BINARY
from pivot_trial import actors as reference
from prism_collect import actors
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest

ROOT = Path("runs/loom")
DEV = range(97030000, 97030064)
POLICIES = ("instinct", "binary", "loom")


def weights(label):
    if label not in POLICIES:
        raise ValueError("unknown arm")
    actors()
    if label == "instinct":
        return reference("instinct")
    from loom_fit import validate

    validate(label)
    return actor_files(ROOT / label)


def verify(label):
    paths = weights(label)
    folder = ROOT / ("eval-" + label)
    if json.loads((folder / "config.json").read_text()) != [
        "eval",
        *map(digest, [BINARY, *paths]),
        list(DEV),
    ] or {f.stem for f in folder.glob("*.gz")} != {
        f"{k}-{s}" for s in DEV for k in ROLES
    }:
        raise ValueError("unexpected eval split or weights")
    return folder, paths


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+", choices=POLICIES)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    for label in a.labels:
        files = weights(label)
        collect(
            ROOT / ("eval-" + label),
            files[:2],
            DEV,
            "eval",
            a.jobs,
            actor=BINARY,
            draft=files[2] if len(files) == 3 else None,
        )
        verify(label)
