"""Same-start policy evaluation. Neither selector nor actor reads a reward score."""

import argparse
import json
from pathlib import Path

import chord_trial
import judge_trial
import proof_trial
import recur_trial
from axis_rollout import OPENINGS
from horizon_collect import BINARY
from soft_fit import actor_files
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest

ROOT = Path("runs/canopy")
DEV = range(97130000, 97130128)
POLICIES = ("instinct", "binary", "recur", "canopy")
NAMES = {
    "rules": "Canopy",
    "binary": "纯胜负",
    "recur": "Recur",
    "instinct": "Instinct",
    "parent": "训练起点",
}


def weights(label):
    if label in ("binary", "canopy"):
        from canopy_fit import validate

        validate(label)
        return actor_files(ROOT / label)
    if label not in ("parent", "instinct", "binary", "recur"):
        raise ValueError("bad actor")
    return recur_trial.weights(label)


def verify(label):
    p = weights(label)
    folder = ROOT / ("eval-" + label)
    if (
        not set(DEV).isdisjoint(
            (
                *CAL,
                *PANEL,
                *TEST,
                *OPENINGS,
                *chord_trial.DEV,
                *judge_trial.DEV,
                *proof_trial.DEV,
                *recur_trial.DEV,
            )
        )
        or json.loads((folder / "config.json").read_text())
        != ["eval", *map(digest, [BINARY, *p]), list(DEV)]
        or {f.stem for f in folder.glob("*.gz")}
        != {f"{k}-{s}" for k in ROLES for s in DEV}
    ):
        raise ValueError("bad evaluation panel")
    return folder, p


def files():
    return {k: weights("canopy" if k == "rules" else k)[-1] for k in NAMES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("label", choices=POLICIES)
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    actor = weights(args.label)
    collect(
        ROOT / ("eval-" + args.label),
        actor[:2],
        DEV,
        "eval",
        args.jobs,
        actor=BINARY,
        draft=actor[2] if len(actor) == 3 else None,
    )
    verify(args.label)
