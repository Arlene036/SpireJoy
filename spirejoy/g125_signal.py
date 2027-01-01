"""Diagnostic derivative at collection time. No card identity and no target for the graph."""

from collections import Counter
from math import sqrt
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g65_panel import paired
from g125_collect import MARK, REPS, SEEDS, trace
from g125_data import compile_data
from v8_collect import digest
from v9_data import decode

OUT = Path("results/graph125-signal.json")


def derivative(z, take, g, chosen):
    """Derivative of log sampled probability along the KG multiplier at lambda=1."""
    if not take[chosen]:
        return 0.0
    k = g[take] / 0.35
    log = z[take]
    w = np.exp(log - log.max())
    return float(g[chosen] / 0.35 - w @ k / w.sum())


def signal(job, meta):
    features = dict(meta["draft"])
    stats = Counter()
    for row in decode(trace(job)):
        if row["n_classes"] == 1 or row["dtype"] in (9, 15):
            continue
        if not row["sample"]:
            raise ValueError("unverified sample")
        if row["dtype"] != 10:
            continue
        take = row["cls_kind"] == 17
        z = row["logits"].astype(float)
        g = np.asarray(features[row["index"]]) @ COEFS["strong"]
        v = derivative(z, take, g, row["a"])
        stats.update(
            menus=1,
            active=int(take.any() and np.ptp(g[take]) > 1e-7),
            nonzero=int(abs(v) > 1e-7),
            slope=v,
        )
    return stats


def report():
    raw, adv, stats = compile_data()
    out = {
        "source": {
            str(p): digest(p)
            for p in (
                MARK,
                Path("g125_signal.py"),
                Path("g27_graph.py"),
                Path("g125_data.py"),
            )
        },
        "groups": stats,
    }
    for h in HEROES:
        example = []
        total = Counter()
        for s in SEEDS:
            values = Counter()
            for i in range(REPS):
                job = (h, s, i)
                q = signal(job, raw[job])
                v, j = adv[job]
                t = sqrt(2) * j - v
                total.update(q)
                values.update(
                    S=q["slope"] * v / REPS,
                    T=q["slope"] * t / REPS,
                    combined=q["slope"] * j / REPS,
                )
            example.append(values)
        out[h] = {
            "sum": total,
            "by_start": {
                k: paired([e[k] for e in example]) for k in ("S", "T", "combined")
            },
        }
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
