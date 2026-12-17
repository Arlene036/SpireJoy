"""Greedy repeat of the coverage ablation on the same 128 development runs."""

import argparse
import json

from horizon_collect import BINARY
from loom_trial import DEV
from loom_trial import verify as sampled
from soft_fit import actor_files
from span_data import ROOT
from span_fit import LABELS, validate
from v9_collect import ROLES, collect, digest

CONTROLS = {"instinct": "instinct", "sampled_rule": "loom", "sampled_win": "binary"}
POLICIES = (*CONTROLS, *LABELS)


def verify(label):
    if label in CONTROLS:
        return sampled(CONTROLS[label])
    validate(label)
    paths = actor_files(ROOT / label)
    folder = ROOT / ("eval-" + label)
    if json.loads((folder / "config.json").read_text()) != [
        "eval",
        *map(digest, [BINARY, *paths]),
        list(DEV),
    ] or {p.stem for p in folder.glob("*.gz")} != {
        f"{role}-{s}" for role in ROLES for s in DEV
    }:
        raise ValueError("different policy or evaluation panel")
    return folder, paths


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=LABELS)
    cli.add_argument("--jobs", type=int, default=6)
    a = cli.parse_args()
    validate(a.label)
    b, c, d = actor_files(ROOT / a.label)
    collect(
        ROOT / ("eval-" + a.label), [b, c], DEV, "eval", a.jobs, actor=BINARY, draft=d
    )
    verify(a.label)
