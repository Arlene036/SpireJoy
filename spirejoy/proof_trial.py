"""Same-start policy evaluation. Neither selector nor actor reads a reward score."""

import argparse
import json
from pathlib import Path

import chord_trial
import judge_trial
from axis_rollout import OPENINGS
from horizon_collect import BINARY
from soft_fit import actor_files
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest

ROOT = Path("runs/proof")
DEV = range(97110000, 97110064)
POLICIES = ("instinct", "binary", "judge", "proof")
NAMES = {
    "rules": "Proof",
    "binary": "纯胜负",
    "judge": "JoyRM 1 策略",
    "instinct": "Instinct",
    "parent": "训练起点",
}


def weights(label):
    if label == "proof":
        from judge_fit import validate

        validate(label)
        return actor_files(ROOT / label)
    if label not in ("parent", "instinct", "binary", "judge"):
        raise ValueError("bad actor")
    return judge_trial.weights(label)


def verify(label):
    p = weights(label)
    folder = ROOT / ("eval-" + label)
    if (
        not set(DEV).isdisjoint(
            (*CAL, *PANEL, *TEST, *OPENINGS, *chord_trial.DEV, *judge_trial.DEV)
        )
        or json.loads((folder / "config.json").read_text())
        != ["eval", *map(digest, [BINARY, *p]), list(DEV)]
        or {f.stem for f in folder.glob("*.gz")}
        != {f"{k}-{s}" for k in ROLES for s in DEV}
    ):
        raise ValueError("bad evaluation panel")
    return folder, p


def files():
    return {k: weights("proof" if k == "rules" else k)[-1] for k in NAMES}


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
