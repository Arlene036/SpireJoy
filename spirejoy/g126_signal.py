"""Measure reward alignment at collection. Bounded effects have no named-card targets."""

from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g65_panel import paired
from g125_signal import derivative
from g126_collect import MARK, REPS
from g126_train import compile_data
from v8_collect import digest

OUT = Path("results/graph126-signal.json")


def report():
    raw, adv, stats = compile_data()
    out = {
        "source": {
            str(p): digest(p)
            for p in (
                MARK,
                Path("g126_signal.py"),
                Path("g125_signal.py"),
                Path("g27_graph.py"),
                Path("g126_train.py"),
            )
        },
        "groups": stats,
    }
    for h in HEROES:
        samples = defaultdict(Counter)
        counts = Counter()
        scale = sqrt(2 + 2 * stats[h]["correlation"])
        for k, rows in raw.items():
            if k[0] != h:
                continue
            sample = samples[k[1]]
            sample.update(groups=1)
            for branch, (s, m) in zip(rows, adv[k], strict=True):
                for tag, r in branch:
                    if tag != "draft":
                        continue
                    g = np.asarray(r["edge"], float) @ COEFS["strong"]
                    mask = r["cls_kind"] == 17
                    v = derivative(r["logits"].astype(float), mask, g, r["a"])
                    counts.update(
                        menus=1,
                        active=int(mask.any() and np.ptp(g[mask]) > 1e-7),
                        nonzero=int(abs(v) > 1e-7),
                    )
                    sample.update(
                        S=v * s / REPS,
                        T=v * (scale * m - s) / REPS,
                        combined=v * m / REPS,
                    )
        out[h] = {
            "sum": counts,
            "starts": len(samples),
            "by_start": {
                k: paired([r[k] / r["groups"] for r in samples.values()])
                for k in ("S", "T", "combined")
            },
        }
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
