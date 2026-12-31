"""Post-hoc logit-scale control. Fit only on training branches and never change an actor."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g65_panel import paired
from g76_train import read_net
from g113_bank import data, pairs, path
from g113_play import ARMS, folder, stamp
from v8_collect import digest

RESULT = Path("results/graph113-scale.json")
ARMS_TESTED = ("local", "full")
GRID = np.array([1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 12, 16])


def profile(d):
    return np.logaddexp(0, -d[:, None] / GRID).mean(0)


def curves(rows, net):
    loss = defaultdict(list)
    margin = defaultdict(list)
    for j in range(0, len(rows), 32):
        hand = rows[j : j + 32]
        b, e, _, mask = batch([r for _, r, _ in hand])
        for (s, _, y), raw, m in zip(hand, net(b, e), mask, strict=True):
            i, k = pairs(y)
            if not len(i):
                continue
            z = raw[m].double().numpy()
            d = z[i] - z[k]
            loss[s].append(profile(d))
            margin[s].append(float(np.abs(d).mean()))
    return (
        list(loss),
        np.stack([np.mean(v, axis=0) for v in loss.values()]),
        np.array([np.mean(v) for v in margin.values()]),
    )


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    result = {
        "source": digest(Path(__file__)),
        "grid": GRID.tolist(),
        "networks": {k: stamp(k)["source"] for k in ARMS_TESTED},
        "banks": {},
    }
    nets = {k: read_net(folder(ARMS[k])).eval() for k in ARMS_TESTED}
    split = {s: list(data(s)) for s in ("train", "hold")}
    result["banks"] = {s: digest(path(s)) for s in split}
    for h in HEROES:
        selected = {}
        out = {}
        for part, records in split.items():
            rows = [(s, r, y) for a, s, r, y in records if a == h]
            out[part] = {}
            scored = {}
            for k, net in nets.items():
                ids, loss, absd = curves(rows, net)
                if k == "local":
                    starts = ids
                if ids != starts:
                    raise ValueError("unpaired openings")
                if part == "train":
                    selected[k] = int(loss.mean(0).argmin())
                optimal = selected[k]
                scored[k] = loss[:, optimal]
                out[part][k] = {
                    "openings": len(ids),
                    "T": float(GRID[optimal]),
                    "raw": float(loss[:, 0].mean()),
                    "scaled": float(scored[k].mean()),
                    "abs_margin": float(absd.mean()),
                }
                if part == "train":
                    out[part][k]["fit"] = loss.mean(0).tolist()
            out[part]["scaled_delta"] = paired(scored["full"] - scored["local"])
        result[h] = out
    return result


if __name__ == "__main__":
    RESULT.write_text(encode(report()) + "\n")
