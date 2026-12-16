"""Fresh simulator-only training on the same starts and PPO budget as the control."""

import argparse
import json
import random
import sys

import torch

from v2_train import digest
from v4_data import TRAIN, D
from v4_train import AGENT, BATCH, fingerprint, guard, inputs, ppo, rollouts, warm
from v5_model import TransformerPolicy

OUTPUT = D / "train" / "v5"
PROTOCOL = "set-transformer-v5.0"


def restore():
    obj = torch.load(OUTPUT / "policy.pt", weights_only=True)
    model = TransformerPolicy()
    model.load_state_dict(obj["state"])
    if (
        obj["inputs"] != inputs()
        or obj["fingerprint"] != fingerprint(model)
        or obj["protocol"] != PROTOCOL
        or obj["agent"] != digest(AGENT)
    ):
        raise ValueError("Model provenance mismatch")
    return model.eval()


def train(workers):
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    torch.manual_seed(4013)
    random.seed(4014)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    source = inputs()
    model = TransformerPolicy()
    summary = {
        "protocol": PROTOCOL,
        "inputs": source,
        "agent": digest(AGENT),
        "initial": fingerprint(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "warm": warm(model, source),
        "ppo": [],
    }
    for start in range(0, len(TRAIN), BATCH):
        pre = fingerprint(model)
        ds = rollouts(model, TRAIN[start : start + BATCH], workers)
        summary["ppo"].append(dict(ppo(model, ds), producer=pre))
        (OUTPUT / "progress.json").write_text(json.dumps(summary, indent=2))
    summary["fingerprint"] = fingerprint(model)
    torch.save({**summary, "state": model.state_dict()}, OUTPUT / "policy.part")
    (OUTPUT / "policy.part").replace(OUTPUT / "policy.pt")
    if fingerprint(restore()) != summary["fingerprint"]:
        raise ValueError("Export mismatch")
    (OUTPUT / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("complete", summary["fingerprint"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    train(cli.parse_args().jobs)
