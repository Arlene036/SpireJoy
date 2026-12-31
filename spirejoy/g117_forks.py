"""Do skip or card advantages inferred from a few simulations repeat on new streams?"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g116_decisions as forks
from g26_eval import HEROES, encode
from g65_panel import paired
from g116_consistency import best
from g117_play import BASE, TEST, settings, stamp
from v8_collect import digest

SIZE = 64
START = 283100000
REPS = 8
RESULT = Path("results/graph117-forks.json")


def constructor(key, h, s, audit):
    if key != "full":
        raise ValueError(key)
    return settings("parent", h, s, audit)


def estimate(row, m):
    """Use two disjoint half-panels. Score the first m streams on the other four."""
    probs = np.asarray(row["p"], float)
    out = np.asarray(row["outcomes"], float)
    skip = row["stop"]
    if (
        probs.ndim != 2
        or probs.shape[0] != 3
        or probs.shape[1] < 3
        or out.shape != (REPS, probs.shape[1], 5)
        or not 0 <= skip < probs.shape[1]
        or not np.isfinite(probs).all()
        or not np.isfinite(out).all()
        or (probs < 0).any()
        or not np.allclose(probs.sum(1), 1)
        or np.ptp(probs[:, skip]) > 1e-7
        or m not in (1, 3, 4)
    ):
        raise ValueError("incomplete panel")
    take = np.arange(probs.shape[1]) != skip
    p = probs[1]
    if not p[take].sum():
        raise ValueError("missing cards")
    q = p[take] / p[take].sum()
    values = []
    for v in (out, np.roll(out, 4, axis=0)):
        label = v[:m, :, 3].mean(0)
        held = v[4:].mean(0)
        future = held[:, 3]
        picked = best(label)
        gap = label[skip] - label[take] @ q
        check = future[skip] - future[take] @ q
        decide = abs(gap) > 1e-5 and abs(check) > 1e-5
        action = float(gap > 1e-5) if abs(gap) > 1e-5 else p[skip]
        values.append(
            {
                "fit": picked @ label - label.mean(),
                "test": picked @ future - future.mean(),
                "vs_policy": (picked - p) @ future,
                "next3": (picked - p) @ held[:, 4],
                "joy": (picked - p) @ held[:, 1],
                "agreement": picked @ best(future),
                "chance": 1 / len(p),
                "decided": float(decide),
                "reversed": float(decide and gap * check < 0),
                "skip_gain": (action - p[skip]) * check,
            }
        )
    return {k: float((values[0][k] + values[1][k]) / 2) for k in values[0]}


def panel(rows):
    scores = {
        m: [estimate(r, m) for r in rows if r["status"] == "ok"] for m in (1, 3, 4)
    }
    scores["4-1"] = [
        {k: a[k] - b[k] for k in a} for a, b in zip(scores[4], scores[1], strict=True)
    ]
    return {
        str(m): {k: paired([r[k] for r in cells]) for k in cells[0]}
        for m, cells in scores.items()
    }


def report(n=0):
    meta = {
        "actor": stamp("parent"),
        "source": digest(Path(__file__)),
        "base": digest(Path("g116_decisions.py")),
        "start": START,
        "size": SIZE,
        "streams": REPS,
    }
    root = BASE / "decisions"
    root.mkdir(exist_ok=True)
    tasks = [(h, s, meta) for s in range(START, START + SIZE) for h in HEROES]
    if any(s in TEST for _, s, _ in tasks):
        raise ValueError("overlap")
    files = [root / f"{h}-{s}.json" for h, s, _ in tasks]
    with patch.multiple(forks, settings=constructor, REPS=REPS, ROOT=root):
        if n:
            with ThreadPoolExecutor(n) as pool:
                for i, _ in enumerate(pool.map(forks.collect, tasks), 1):
                    if i % 8 == 0:
                        print(i, flush=True)
        if any(not f.exists() for f in files):
            raise ValueError("incomplete intervention")
        out = {"meta": meta, "records": [digest(f) for f in files]}
        for h in HEROES:
            rows = [forks.collect(t) for t in tasks if t[0] == h]
            out[h] = {"effects": forks.describe(rows), "replication": panel(rows)}
        return out


if __name__ == "__main__":
    result = report(int(sys.argv[1]))
    RESULT.write_text(encode(result) + "\n")
    for h in HEROES:
        print(
            h, result[h]["effects"]["eligible"], result[h]["replication"]["4-1"]["test"]
        )
