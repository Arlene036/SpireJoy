"""Same-opening greedy run benchmark, separate from every training fork."""

import argparse
import json

import weave_trial
from horizon_collect import BINARY
from junction_collect import ROOT
from junction_fit import LABELS, validate
from relay_cache import wait_for
from soft_fit import actor_files
from v9_collect import ROLES, collect, digest
from weave_eval import collect as measure
from weave_trial import DEV

POLICIES = ("instinct", "binary", "weave", *LABELS)
NAMES = {
    "rules": "Junction",
    "victory": "纯胜负 + 分叉",
    "binary": "纯胜负",
    "weave": "Weave",
    "instinct": "原版 Instinct",
    "parent": "共同起点",
}


def weights(label):
    if label not in LABELS:
        return weave_trial.verify(label)[1]
    validate(label)
    return actor_files(ROOT / label)


def verify(label):
    if label not in LABELS:
        return weave_trial.verify(label)
    paths = weights(label)
    loc = ROOT / ("eval-" + label)
    if json.loads((loc / "config.json").read_text()) != [
        "eval",
        *map(digest, [BINARY, *paths]),
        list(DEV),
    ] or {f.stem for f in loc.glob("*.gz")} != {f"{r}-{s}" for r in ROLES for s in DEV}:
        raise ValueError("invalid development panel")
    return loc, paths


def menu_files():
    return {k: weights("junction" if k == "rules" else k)[-1] for k in NAMES}


def run(label, jobs, timeout):
    wait_for(ROOT / label / "summary.json", timeout)
    actor = weights(label)
    collect(
        ROOT / ("eval-" + label),
        actor[:2],
        DEV,
        "eval",
        jobs,
        actor=BINARY,
        draft=actor[2],
    )
    verify(label)
    print("verified", label, flush=True)
    stats = measure(label, jobs, checker=verify, root=ROOT)
    print("measured", label, stats["roles"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("arm", choices=LABELS)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--timeout", type=int, default=0)
    args = cli.parse_args()
    run(args.arm, args.jobs, args.timeout)
