"""Exploratory combat control. Keep achieved clears distinct from partial progress."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g45_train import combat, dataset, fit
from g46_data import OUT
from v8_collect import digest


def relabel(row):
    # Remove the common minimum across actions within each continuation.
    # This also removes unavoidable effects after the fork, so it is an
    # action-relative measure, not an estimate of counterfactual causation.
    future = np.array(row["returns"], dtype=np.float64)
    combat(row, "tactical")
    hit, blocked, clear = (future[:, :, i] for i in (3, 4, 5))
    hit = hit - hit.min(axis=1, keepdims=True)
    blocked = blocked - blocked.min(axis=1, keepdims=True)
    effect = np.where(clear > 0, 1.0, 0.75 * np.minimum(1.0, (hit + 2 * blocked) / 60))
    # Reuse the fixed optimizer's capped turn term without changing raw data.
    future[:, :, 3] = 60 * effect
    future[:, :, 4:6] = 0
    return {**row, "returns": future}


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, info = dataset("train", "turn")
    root = OUT / "heads" / "finish"
    fit("tactical", [relabel(r) for r in rows], info, root)
    path = root / "tactical" / "training.json"
    data = json.loads(path.read_text())
    data.update(study="finish")
    data["files"]["g46_tactics.py"] = digest(Path("g46_tactics.py"))
    path.write_text(encode(data))


if __name__ == "__main__":
    main()
