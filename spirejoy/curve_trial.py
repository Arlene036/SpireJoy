"""Test a convex terminal payoff on two frozen sampling plans."""

import argparse
import json
from pathlib import Path

from cover_trial import evaluator
from match_trial import ROOT as MATCHED
from match_trial import SCHEDULE
from pulse_fit import ARMS, EPOCHS, LR, SEED, evaluate, train
from pulse_reward import REFERENCE, Pulse
from pulse_schedule import ROOT as COVER
from pulse_schedule import SELECTED, verify
from v9_collect import digest, weights

ROOT = Path("runs/curve")
PLANS = {"cover": (COVER, SELECTED, False), "matched": (MATCHED, SCHEDULE, True)}


class Cubic(Pulse):
    """Only the training target changes. Raw signals and calibration stay fixed."""

    def target(self, game):
        return super().target(game) ** 3


def metadata(plan, arm):
    source, sweep, _ = PLANS[plan]
    path = ROOT / plan / "pulse" if arm == "cubic" else source / arm
    d = json.loads((path / "summary.json").read_text())
    role = "pulse" if arm == "cubic" else arm
    if (
        d.get("scorer", "Pulse") != ("Cubic" if arm == "cubic" else "Pulse")
        or d["smoke"]
        or d["alpha"] != ARMS[role]
        or d["arm"] != role
        or d["lr"] != LR
        or d["seed"] != SEED
        or len(d["epochs"]) != EPOCHS
        or d["reference"] != digest(REFERENCE)
        or d["training"]["roots_sha256"] != digest(sweep / "roots.json")
        or d["actors"] != [digest(f) for f in weights(path)]
    ):
        raise ValueError("mismatched treatment or control")
    return d


def sampling_identity(doc):
    """Drop target-dependent sums only. All counts and manifests must match."""
    data = doc["training"]
    return {
        k: {a: x for a, x in v.items() if not a.endswith("_J")}
        if k in ("old", "sweep")
        else v
        for k, v in data.items()
    }


def validate(plan):
    arms = {k: metadata(plan, k) for k in ("win", "pulse", "cubic")}
    if any(
        sampling_identity(d) != sampling_identity(arms["win"]) for d in arms.values()
    ):
        raise ValueError("sampling plans differ")
    return arms


def fit(plan):
    _, sweep, locked = PLANS[plan]
    verify(dest=sweep, match_act=locked)
    for arm in ("win", "pulse"):
        metadata(plan, arm)
    train(
        sweep=sweep,
        root=ROOT / plan,
        version="cubic-" + plan,
        scorer=Cubic,
        arms=("pulse",),
    )
    validate(plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("fit", "eval"))
    cli.add_argument("plan", choices=tuple(PLANS))
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.mode == "fit":
        fit(args.plan)
    else:
        validate(args.plan)
        evaluate("pulse", args.jobs, root=ROOT / args.plan, actor=evaluator())
