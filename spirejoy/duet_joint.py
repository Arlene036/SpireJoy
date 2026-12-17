"""Matched joint PPO. Crossed post-pick trajectories are rank-only."""

import json
from pathlib import Path

from compass_fit import train
from duet_data import training
from duet_trial import NEW, ROOT
from orbit_fit import manifest as prior
from switch_fit import restore
from tempo_data import SEED
from v9_collect import digest

OBJECTIVES = dict(zip(NEW, ("win", "duet"), strict=True))


def config():
    return {
        "parent": prior(),
        "reward": digest(Path(__file__).with_name("duet_reward.py")),
        "sample": digest(Path(__file__).with_name("duet_data.py")),
    }


def checkpoint(label):
    return ROOT / (label + "-ppo.pt")


def fit(label, sample, info):
    import torch

    torch.manual_seed(SEED)
    model, opt = restore()
    objective = OBJECTIVES[label]
    path = checkpoint(label)
    if path.exists():
        state = load(label, info)
        return state["updates"]
    updates = train(model, opt, sample, objective)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "objective": objective,
            "updates": updates,
            "training": info,
            "config": config(),
        },
        tmp,
    )
    tmp.replace(path)
    return updates


def load(label, info):
    import torch

    state = torch.load(checkpoint(label), map_location="cpu", weights_only=True)
    if (
        state["objective"] != OBJECTIVES[label]
        or json.loads(json.dumps(state["training"])) != json.loads(json.dumps(info))
        or state["config"] != config()
        or len(state["updates"]) != 3
        or not all(
            -1e-6 <= x["shift"]["kl"] <= 0.03 and x["ppo"]["draws"] == info["draws"]
            for x in state["updates"]
        )
    ):
        raise ValueError("inconsistent joint checkpoint")
    return state


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    sample, *_, info = training()
    print("sample", json.dumps(info), flush=True)
    for label in NEW:
        fit(label, sample, info)
