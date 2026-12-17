"""One joint, on-policy rule-guided update with the common V8-B initial batch."""

import json
from pathlib import Path

from experience_vector import Taste
from v9_collect import PANEL, PARENT, ROLES, collect, digest, train_starts, weights

HERE = Path("runs/vector")
SOURCE = HERE / "initial"
MODEL = HERE / "V9"
CONTROL = HERE / "W"
TASTE = Taste(burst=0.10, chain=0.20, reuse=0.40, opening=0.10, sustain=0.20)


def inputs():
    meta = json.loads((SOURCE / "config.json").read_text())
    starts = train_starts(0, 0)
    if len(meta) != 5 or meta != [
        "train",
        meta[1],
        *(digest(f) for f in weights(PARENT)),
        list(starts),
    ]:
        raise ValueError("initial behavior policy or split does not match")
    return [(role, i, SOURCE / f"{role}-{i}.gz") for i in starts for role in ROLES]


def train(model):
    import torch

    from v9_train import step

    if model.exists():
        raise FileExistsError("choose a fresh output directory")
    torch.set_num_threads(3)
    torch.manual_seed(96400000)
    step(inputs(), PARENT, HERE, [model.name], 96400000, taste=TASTE)


def evaluate(model, jobs):
    info = json.loads((model / "summary.json").read_text())
    if info.get("rule_weights") != vars(TASTE) or info["actors"] != [
        digest(f) for f in weights(model)
    ]:
        raise ValueError("unexpected checkpoint")
    collect(HERE / ("eval-" + model.name), weights(model), PANEL, "eval", jobs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("collect", "train", "eval"))
    parser.add_argument("--jobs", default=5, type=int)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    model = CONTROL if args.control else MODEL
    if args.action == "collect":
        collect(SOURCE, weights(PARENT), train_starts(0, 0), "train", args.jobs)
    elif args.action == "train":
        train(model)
    else:
        evaluate(model, args.jobs)
