"""Score the delayed-credit ablation on the unmodified Relay panel."""

import argparse
import json

import relay_trial
from flux_fit import FIT, validate
from flux_observe import ROOT
from horizon_collect import BINARY
from relay_trial import DEV
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest

POLICIES = ("instinct", "binary", "relay", "flux")


def weights(label):
    if label not in POLICIES:
        raise ValueError("wrong trial")
    if label != "flux":
        return relay_trial.weights(label)
    validate()
    return actor_files(FIT)


def verify(label):
    if label != "flux":
        return relay_trial.verify(label)
    files = weights(label)
    folder = ROOT / "eval-flux"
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
    files = weights("flux")
    collect(
        ROOT / "eval-flux", files[:2], DEV, "eval", a.jobs, actor=BINARY, draft=files[2]
    )
    verify("flux")
    print("verified flux")
