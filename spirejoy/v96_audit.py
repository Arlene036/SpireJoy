"""Check paired state prefixes and what survived sampling. No policy updates."""

import json
from collections import Counter

import numpy as np
import torch

from v9_collect import ROLES, read
from v95_transfer import retained
from v96_run import BLOCK, CONTROL, GRID, MODEL, OUT


def prefix(x, y, left, right):
    """Compare every stored tower and its 256-wide hidden state up to the intervention."""
    if x.get("fork") != y.get("fork"):
        raise ValueError("different branch")
    ends = []
    for row in (x, y):
        ends.append(row["picks"][0][-1] + 1 if row["picks"] else row["end"])
    a, b = [
        s[row["start"] : end]
        for row, s, end in zip((x, y), (left, right), ends, strict=True)
    ]
    if a.shape != b.shape or not np.array_equal(a, b):
        raise ValueError("state changed before exploration")
    return len(a)


def state_rows(path):
    return np.memmap(path.with_suffix(".bin.h"), dtype="<u4", mode="r").reshape(-1, 257)


def check_pairs():
    totals = {r: Counter() for r in ROLES}
    for s in BLOCK:
        for r in ROLES:
            a, b = [p / "train" / f"{r}-{s}.gz" for p in (GRID, OUT)]
            left, right = state_rows(a), state_rows(b)
            for x, y in zip(read(a)[1:], read(b)[1:], strict=True):
                totals[r]["states"] += prefix(x, y, left, right)
                totals[r]["suffixes"] += 1
    return totals


if __name__ == "__main__":
    torch.set_num_threads(2)
    if not (OUT / "evaluated").is_file():
        raise ValueError("wait for both policy evaluations")
    data = {
        "matched_prefix": check_pairs(),
        "T1": retained(GRID, CONTROL),
        "T4": retained(OUT, MODEL),
    }
    (OUT / "audit.json").write_text(json.dumps(data, indent=2) + "\n")
    print(data)
