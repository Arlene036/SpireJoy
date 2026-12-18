"""Matched, greedy evaluation of active reuse with existing controls."""

import argparse
import json

import flux_trial
from horizon_collect import BINARY
from relay_trial import DEV
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest
from weave_capture import ROOT
from weave_fit import FIT, validate

POLICIES = ("instinct", "binary", "relay", "flux", "weave")


def weights(label):
    if label not in POLICIES:
        raise ValueError("wrong trial")
    if label != "weave":
        return flux_trial.weights(label)
    validate()
    return actor_files(FIT)


def verify(label):
    if label != "weave":
        return flux_trial.verify(label)
    files = weights(label)
    folder = ROOT / "eval-weave"
    if json.loads((folder / "config.json").read_text()) != [
        "eval",
        *map(digest, [BINARY, *files]),
        list(DEV),
    ] or {p.stem for p in folder.glob("*.gz")} != {
        f"{r}-{s}" for r in ROLES for s in DEV
    }:
        raise ValueError("changed cohort or policy")
    return folder, files


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=3)
    a = cli.parse_args()
    files = weights("weave")
    collect(
        ROOT / "eval-weave",
        files[:2],
        DEV,
        "eval",
        a.jobs,
        actor=BINARY,
        draft=files[2],
    )
    verify("weave")
    print("verified weave")
