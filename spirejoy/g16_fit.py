"""Keep the current optimizer, labels, and policy arms pinned separately."""

import json
import sys
from pathlib import Path

from g7_probe import network
from g15_collect import ROOT, START, digest, write
from g15_data import load
from g15_fit import ALPHA, STEPS, fit, sources
from g15_fit import CONFIG as REGISTRY
from g16_collect import OUT
from g16_data import setup, training

# suffix policy, reward column, draft prior in the PPO update
CONFIG = {
    "guide": ("graph", 2, "auto"),
    "win": ("graph", 0, "auto"),
    "strong": ("graph", 2, 5.0),
    "internal": ("graph", 2, None),
    "dual": ("both", 2, "auto"),
    "heat": ("combat", 2, "auto"),
    "uniform": ("flat", 2, "auto"),
}


def actor(key):
    # Preserve the sealed optimizer's file naming and original provenance.
    return f"g16_{key}_v15"


def provenance(key):
    mode, col, weight = CONFIG[key]
    folder = OUT / mode / "labels"
    return {
        "arm": key,
        "reward_column": col,
        "prior": weight,
        "suffix": setup(mode),
        "branch_labels": digest(folder / "records.json"),
        "code": digest(Path(__file__)),
        "optimizer": sources(),
        "coefficient": ALPHA,
        "steps": STEPS,
    }


def verified(key):
    root = ROOT / actor(key)
    meta = json.loads((root / "suffix.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if (
        meta != {**provenance(key), "fit": digest(root / "summary.json")}
        or summary["sources"] != sources()
    ):
        raise ValueError("training receipts changed")
    return summary


def main(keys):
    import torch

    torch.set_num_threads(4)
    data = load(network(START)[0])
    for key in keys:
        name = actor(key)[:-2]
        mode, col, weight = CONFIG[key]
        base = ROOT / actor(key)
        if (base / "suffix.json").exists():
            verified(key)
            continue
        info = provenance(key)
        batch = training(data, mode)
        if name in REGISTRY:
            raise ValueError("duplicate actor")
        REGISTRY[name] = (col, weight)
        try:
            fit(name, batch)
        finally:
            del REGISTRY[name]
        write(base / "suffix.json", {**info, "fit": digest(base / "summary.json")})
        verified(key)


if __name__ == "__main__":
    main(sys.argv[1:] or CONFIG)
