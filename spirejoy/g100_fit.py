"""Measure whether learned action gaps move toward the actual pair labels."""

from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import numpy as np
import torch

from g26_eval import encode
from g26_model import batch
from g65_panel import paired
from g100_audit import actor
from g100_bank import INDEX
from g100_fresh import INDEX as OTHER
from g100_fresh import load
from g100_play import stamp
from g100_train import PER_GROUP, rows, utilities, weights
from v8_collect import digest


def exposures():
    pool = rows("full")
    count = Counter()
    for i in range(104, 128):
        rng = Random(1000202 + i)
        for group in pool.values():
            for r, _ in rng.sample(group, PER_GROUP):
                count[r["opening"], r["index"]] += 1
    if sum(count.values()) != 24 * 4 * PER_GROUP:
        raise ValueError("invalid history")
    return [
        x
        for group in pool.values()
        for x in group
        if count[x[0]["opening"], x[0]["index"]]
    ]


def loss_vector(z, q):
    w = q.numpy()
    gap = z[:, None] - z[None, :]
    return np.asarray(
        [(w * np.logaddexp(0, -gap)).sum(), (w * (gap > 0)).sum(), w.sum()]
    )


TEMPERATURES = (
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    6.0,
    8.0,
    12.0,
    16.0,
    32.0,
)


def measure(records, base, full, select=None):
    info = defaultdict(list)
    for j in range(0, len(records), 16):
        group = records[j : j + 16]
        b, e, _, _ = batch([r for r, _ in group])
        x, y = [net(b, e).double().numpy() for net in (base, full)]
        for (r, q), u, v in zip(group, x, y, strict=True):
            info[r["opening"]].append(
                [
                    loss_vector(z[: len(q)], q)
                    for z in (u, v, *[u / t for t in TEMPERATURES])
                ]
            )
    scores = np.stack([np.mean(g, 0) for g in info.values()])
    a, b, *grid = scores.mean(0)
    if select is None:
        select = TEMPERATURES[int(np.argmin([x[0] for x in grid]))]
    at = TEMPERATURES.index(select)
    if abs(a[1] - grid[at][1]) > 1e-7:
        raise ValueError("temperature changed order")
    return {
        "menus": len(records),
        "openings": len(info),
        "correct_mass": [a[1] / a[2], b[1] / b[2]],
        "loss": [a[0], b[0]],
        "temperature": select,
        "control_loss": float(grid[at][0]),
        "against_control": paired(scores[:, 1, 0] - scores[:, at + 2, 0]),
        "loss_difference": paired(scores[:, 1, 0] - scores[:, 0, 0]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        base, full = actor("fixed"), actor("full")
        training = exposures()
        fresh = [
            (r, weights(u))
            for r in load()
            if (u := utilities(r["returns"], "full")) is not None
        ]
        out = {
            "source": digest(Path(__file__)),
            "train": digest(INDEX),
            "external": digest(OTHER),
            "actors": {k: stamp(k) for k in ("fixed", "full")},
        }
        for t in (1, 10):
            seen = measure([v for v in training if v[0]["depth"] == t], base, full)
            out[str(t)] = {
                "seen": seen,
                "fresh": measure(
                    [v for v in fresh if v[0]["depth"] == t],
                    base,
                    full,
                    seen["temperature"],
                ),
            }
        Path("results/graph100-fit.json").write_text(encode(out) + "\n")
