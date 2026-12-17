"""Matched reward ablation. Reuse exactly the Compass states and optimizer."""

import json
from pathlib import Path

import compass_fit
from cascade_reward import KNOTS, Cascade
from cascade_trial import ROOT, validate_split
from compass_data import dataset
from v9_collect import digest

ARMS = {"cascade": ("cascade", 1.0)}


def manifest():
    cfg = compass_fit.manifest()
    del cfg["tempo"]
    return {
        **cfg,
        "cascade": digest(KNOTS),
        "reward_code": digest(Path(__file__).with_name("cascade_reward.py")),
    }


def validated(label="cascade"):
    return compass_fit.validated(label, root=ROOT, arms=ARMS, config=manifest)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    validate_split()
    refs = compass_fit.check_pairs()
    data = dataset(scorer=Cascade)
    print("data", json.dumps(data[-1]), flush=True)
    if data[-1] != refs["win"]["training"]:
        raise ValueError("inputs differ across reward arms")
    compass_fit.fit(
        data, "cascade", root=ROOT, arms=ARMS, config=manifest, project="cascade"
    )
    validated()
