"""Estimate repeatability of action advantages in the actual training forks.

Equal weight per menu and uniform action contrasts within a menu. Bootstrap
whole training batches to keep the two draws and all alternatives together.
The data come from an evolving actor. Intervals describe this training run.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g80_play import BASE, KEYS, PRE, STEPS
from v8_collect import digest

METRICS = ("J", "W", "acts", "engine", "next", "strict", "full")


def measure(row):
    n = row["options"]
    if n < 2 or row["phase"] != "draft" or len(row["kinds"]) != n:
        raise ValueError("invalid fork")
    v = np.asarray(row["values"], float).reshape(2, n, 6)
    if not np.isfinite(v).all() or not np.isin(v[:, :, 0], (0, 1)).all():
        raise ValueError("bad returns")
    w, j, a, e, _, q = v.transpose(2, 0, 1)
    vals = np.stack((j, w, a, e, q, (w + j) / 2, (w + j + a) / 2), axis=-1)
    d = vals - vals.mean(axis=1, keepdims=True)
    cross = (d[0] * d[1]).mean(axis=0)
    total = (d * d).mean(axis=(0, 1))
    return np.stack((cross, total), axis=1)


def summarize(groups):
    by_step = np.array(groups)
    x = by_step.sum(0)
    rng = np.random.default_rng(8001)
    indices = rng.integers(len(groups), size=(2000, len(groups)))
    boot = by_step[indices].sum(1)
    out = {}
    for i, k in enumerate(METRICS):
        numer, denom = x[i]
        b = boot[:, i, :]
        valid = b[b[:, 1] > 0]
        if denom == 0:
            out[k] = None
        else:
            ci = np.quantile(valid[:, 0] / valid[:, 1], [0.025, 0.975])
            out[k] = [float(numer / denom), *ci.tolist()]
    return out


def main():
    docs = {}
    for arm in KEYS:
        log = BASE / arm / "train.jsonl"
        data = list(map(json.loads, log.read_text().splitlines()))
        if len(data) != STEPS:
            raise ValueError("incomplete training")
        cells = defaultdict(list)
        counts = defaultdict(int)
        seen = set()
        for step in data[PRE:]:
            group = {h: np.zeros((len(METRICS), 2)) for h in HEROES}
            for row in step["outcomes"]:
                h = row["hero"]
                if (h, row["opening"]) in seen:
                    raise ValueError("repeated state")
                seen.add((h, row["opening"]))
                group[h] += measure(row)
                counts[h] += 1
            for h, x in group.items():
                cells[h].append(x)
        observed = sum(r["observed_drafts"] for r in data[PRE:])
        if len(seen) != sum(r["used_drafts"] for r in data[PRE:]):
            raise ValueError("not all drafts matched")
        docs[arm] = {
            "history": digest(log),
            "observed": observed,
            "counts": dict(counts),
            "heroes": {h: summarize(cells[h]) for h in HEROES},
        }
    result = {"code": digest(Path(__file__)), "arms": docs}
    Path("results/graph80-repeat.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
