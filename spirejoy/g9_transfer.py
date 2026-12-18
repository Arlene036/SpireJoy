"""With all queries disabled, measure public-context response before and after training."""

from pathlib import Path

import numpy as np

from g4_probe import movement
from g6_probe import conditional
from g7_probe import network, prepare, scores
from g8_collect import ROLES, write
from g9_collect import HIGH
from g9_run import ARMS
from kg_monitor import contexts

DEST = Path("results/graph9-context.json")


def run():
    import torch

    torch.set_num_threads(2)
    meta, ix, pairs = contexts()
    k = np.stack([v for _, v in meta])
    empty = [([], r["opts"], r["act"]) for r, _ in meta]
    batch = prepare(meta, empty, False)
    pred = {}
    for key in ("start", "sparse", "win", "wide", "postwin", "balanced", "strong"):
        net, _ = network(ARMS.get(key, HIGH))
        pred[key] = np.stack(scores(batch, net))
    report = {}
    for h in ROLES:
        idx = ix[h]
        rows = report[h] = {}
        a, b, u, v = np.asarray(pairs[h]).T
        for key, z in pred.items():
            row = rows[key] = {"visible": conditional(z, pairs[h])}
            for base in ["start", "sparse", "win", "wide", "postwin", "balanced"]:
                y = pred[base]
                d = z - y
                signal = d[a, u] - d[a, v] - d[b, u] + d[b, v]
                row[base] = {
                    **movement(y[idx], z[idx], k[idx]),
                    "increased": int((signal > 1e-4).sum()),
                    "decreased": int((signal < -1e-4).sum()),
                    "mean_gap_change": float(signal.mean()),
                }
            print(
                h,
                key,
                row["start"]["changed"],
                row["visible"]["positive"],
                round(row["visible"]["mean_gap"], 4),
            )
    write(DEST, report)


if __name__ == "__main__":
    run()
