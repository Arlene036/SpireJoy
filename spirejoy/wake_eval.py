"""Use identical openings and actor interfaces. Only monitor after complete decisions."""

import argparse
import json

import tandem_eval
import wake_fit
from canopy_trial import DEV
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest
from wake_observe import BINARY, ROOT


def actors(label):
    if label in ("binary", "tandem"):
        return tandem_eval.actors(label)
    if label != "wake":
        raise ValueError("invalid actor")
    wake_fit.validate()
    return actor_files(ROOT / label)


def check(label):
    folder = ROOT / ("eval-" + label)
    if json.loads((folder / "config.json").read_text()) != [
        "trace-eval",
        *map(digest, [BINARY, *actors(label)]),
        list(DEV),
    ] or {p.stem for p in folder.glob("*.gz")} != {
        f"{k}-{s}" for k in ROLES for s in DEV
    }:
        raise ValueError("invalid evaluation")
    return folder


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=["wake", "binary"])
    cli.add_argument("--jobs", type=int, default=5)
    args = cli.parse_args()
    policy = actors(args.label)
    collect(
        ROOT / ("eval-" + args.label),
        policy[:2],
        DEV,
        "trace-eval",
        args.jobs,
        actor=BINARY,
        draft=policy[2],
    )
    print("verified", check(args.label))
