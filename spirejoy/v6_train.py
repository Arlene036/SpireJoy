"""Fresh simulator-only training on the same starts and PPO budget as the control."""

import argparse
import json
import random
import sys
from hashlib import sha256

import numpy as np
import torch

from v2_net import entities
from v2_train import digest
from v4_data import TRAIN, D
from v4_train import AGENT, BATCH, fingerprint, guard, inputs, ppo, rollouts, warm
from v6_model import DraftPolicy, reward_menu

OUTPUT = D / "train" / "v6"
PROTOCOL = "independent-draft-v6.0"


REGIMES = ("standard", "cold", "fresh_id")


def destination(regime):
    if regime not in REGIMES:
        raise ValueError("Unknown initialization")
    return OUTPUT if regime == "standard" else OUTPUT / regime


def build(regime):
    model = DraftPolicy()
    if regime == "fresh_id":
        # Unique stable identities, shared across upgrades, on the same RMS scale.
        table = entities().copy()
        ids = table[1:, 0, :256]
        rng = np.random.default_rng(6041)
        fresh = rng.standard_normal(ids.shape, dtype=np.float32) * np.sqrt(
            np.mean(ids**2)
        )
        table[1:, :, :256] = fresh[:, None, :]
        model.entity_table = table
        model.register_buffer(
            "id_digest",
            torch.tensor(list(sha256(fresh.tobytes()).digest()), dtype=torch.uint8),
        )
    return model


def restore(regime="standard"):
    dest = destination(regime)
    obj = torch.load(dest / "policy.pt", weights_only=True)
    model = build(regime)
    if regime == "fresh_id" and not torch.equal(
        model.id_digest, obj["state"]["id_digest"]
    ):
        raise ValueError("ID table mismatch")
    model.load_state_dict(obj["state"])
    if (
        bool(model.draft_prior)
        or obj["inputs"] != inputs()
        or obj["fingerprint"] != fingerprint(model)
        or obj.get("regime", "standard") != regime
        or obj["protocol"] != PROTOCOL
        or obj["agent"] != digest(AGENT)
    ):
        raise ValueError("Model provenance mismatch")
    return model.eval()


def train(workers, regime="standard"):
    dest = destination(regime)
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    torch.manual_seed(4013)
    random.seed(4014)
    dest.mkdir(exist_ok=True, parents=True)
    source = inputs()
    model = build(regime)
    # Match the residual control scoring convention during optional warm-up.
    model.draft_prior.fill_(True)
    summary = {
        "protocol": PROTOCOL,
        "inputs": source,
        "agent": digest(AGENT),
        "initial": fingerprint(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "warm": warm(model, source) if regime != "cold" else None,
        "ppo": [],
    }
    if regime != "standard":
        summary["regime"] = regime
    # Reproduce only the reference shuffle RNG consumption (3 x 5,238 rows).
    if regime == "cold":
        for _ in range(3):
            random.shuffle(list(range(5238)))
    model.draft_prior.fill_(False)
    for start in range(0, len(TRAIN), BATCH):
        pre = fingerprint(model)
        ds = rollouts(model, TRAIN[start : start + BATCH], workers)
        summary["ppo"].append(
            dict(
                ppo(model, ds, no_kl=reward_menu),
                producer=pre,
                independent_menus=sum(17 in p["kinds"] for d in ds for p in d["path"]),
            )
        )
        (dest / "progress.json").write_text(json.dumps(summary, indent=2))
    summary["fingerprint"] = fingerprint(model)
    torch.save({**summary, "state": model.state_dict()}, dest / "policy.part")
    (dest / "policy.part").replace(dest / "policy.pt")
    if fingerprint(restore(regime)) != summary["fingerprint"]:
        raise ValueError("Export mismatch")
    (dest / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("complete", summary["fingerprint"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--regime", choices=REGIMES, default="standard")
    args = cli.parse_args()
    train(args.jobs, args.regime)
