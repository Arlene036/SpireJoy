"""Estimate repeatability of action advantages in the actual training forks.

Equal weight per menu and uniform action contrasts within a menu. Bootstrap
whole training batches to keep the two half-means and all alternatives together.
The data come from an evolving actor. Intervals describe this training run.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g83_play import BASE, KEYS, PRE, STEPS
from v8_collect import digest

METRICS = ("J", "W", "bonus", "engine", "next", "strict", "full")


def means(row):
    n = row["options"]
    v = np.asarray(row["values"], float).reshape(4, n, 6).copy()
    a = row["act"]
    if (
        a not in (1, 2, 3)
        or not np.isfinite(v).all()
        or not np.isin(v[:, :, 0], (0, 1)).all()
        or not np.isin(v[:, :, 2], (0, 1, 2)).all()
    ):
        raise ValueError("invalid raw trials")
    v[:, :, 2] = 0.1 * ((a < 3) & (v[:, :, 2] >= a))
    return v.reshape(2, 2, n, 6).mean(1)


def measure(row):
    n = row["options"]
    if (
        n < 2
        or row["phase"] not in ("draft", "early", "middle", "late")
        or len(row["kinds"]) != n
    ):
        raise ValueError("invalid fork")
    v = means(row)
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


def independent(rows):
    """Deduplicate restored states by exact prefix position on a unique path per opening."""
    unique = set()
    useful = set()
    both = set()
    wins = changes = agreements = 0
    for r in rows:
        v = means(r)[:, :, 0]
        u = (r["opening"], r["at"])
        unique.add(u)
        wins += int(2 * v.sum())
        if np.ptp(v.mean(axis=0)) > 0:
            useful.add(u)
            changes += 1
        gaps = v[:, :, None] - v[:, None, :]
        if (gaps[0] * gaps[1] > 0).any():
            both.add(u)
            agreements += 1
    return {
        "uses": len(rows),
        "positions": len(unique),
        "wins": wins,
        "changes": changes,
        "changing_positions": len(useful),
        "changing_starts": len({s for s, _ in useful}),
        "agree": agreements,
        "agree_positions": len(both),
    }


def main():
    docs = {}
    for arm in KEYS:
        log = BASE / arm / "train.jsonl"
        data = list(map(json.loads, log.read_text().splitlines()))
        if len(data) != STEPS:
            raise ValueError("incomplete training")
        cells = defaultdict(list)
        counts = defaultdict(int)
        seen = 0
        for step in data[PRE:]:
            group = {h: np.zeros((len(METRICS), 2)) for h in HEROES}
            for row in step["outcomes"]:
                h = row["hero"]
                seen += 1
                group[h] += measure(row)
                counts[h] += 1
            for h, x in group.items():
                cells[h].append(x)
        observed = sum(r["observed_drafts"] for r in data[PRE:])
        if seen != sum(r["used_drafts"] for r in data[PRE:]):
            raise ValueError("not all drafts matched")
        docs[arm] = {
            "history": digest(log),
            "observed": observed,
            "counts": dict(counts),
            "direct": {
                h: {
                    key: independent(
                        [
                            r
                            for b in data[PRE:]
                            for r in b["outcomes"]
                            if r["hero"] == h and (key == "all" or r["phase"] == key)
                        ]
                    )
                    for key in ("draft", "early", "middle", "late", "all")
                }
                for h in HEROES
            },
            "heroes": {h: summarize(cells[h]) for h in HEROES},
        }
    result = {"code": digest(Path(__file__)), "arms": docs}
    Path("results/graph83-repeat.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
