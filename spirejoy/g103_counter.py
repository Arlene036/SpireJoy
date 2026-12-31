"""Does asking for a strong finish prefer dying before the build gets tested again?"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g100_bank as bank
from g26_eval import HEROES, encode
from g65_panel import paired
from g102_bank import INDEX, read
from g102_play import settings
from joyrm.paired103 import battles, summaries
from v8_collect import digest

FIELDS = ("win", "old", "next", "second", "third", "output", "valid", "full", "peak")
RANKS = ("old", "full", "peak", "next", "three", "mixed")
OUTCOMES = ("win", "old", "next", "three", "full", "peak")
original = bank.labels


def extend(g, start):
    base = original(g, start)
    proposed = summaries(battles(g))
    if abs(base[1] - proposed["old"]) > 1e-9:
        raise ValueError("terminal drift")
    return [*base, proposed["full"], proposed["peak"]]


def replay(job):
    task, row = job
    bank.collect(task)
    with np.load(bank.path(task), allow_pickle=False) as z:
        y = z["returns"]
        if not np.array_equal(y[:, :, :7], row["returns"]) or not np.array_equal(
            z["logits"], row["logits"]
        ):
            raise ValueError("changed opening, battle or continuation")
    return y


def cost(y):
    """Average over 3 held streams per root. Ties split their mass."""
    if (
        y.ndim != 3
        or y.shape[0] != 3
        or y.shape[2] != len(FIELDS)
        or y.shape[1] < 2
        or not (y[:, :, 6] == 1).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid panel")
    w, j, c, a, b, _, _, tail, peak = np.moveaxis(y, 2, 0)
    mid = (c + a + b) / 3
    rank = np.stack([w + j, w + tail, w + peak, c, mid, w + tail + mid], -1)
    targets = np.stack([w, j, c, mid, tail, peak], -1)
    gains = []
    flips = []
    for i, held in enumerate(targets):
        value = np.delete(rank, i, axis=0).mean(0)
        best = value >= value.max(0) - 1e-7
        gains.append((best / best.sum(0)).T @ held - held.mean(0))
        flips.append(~(best & best[:, 0:1]).any(0))
    return np.mean(gains, axis=0), np.mean(flips, axis=0)


def study(groups):
    ok = [y for y in groups if y[:, :, 6].all()]
    gains, flips = map(np.stack, zip(*(cost(y) for y in ok), strict=True))
    return {
        "menus": len(groups),
        "valid": len(ok),
        "continuations": sum(v.shape[0] * v.shape[1] for v in ok),
        "won": int(sum(v[:, :, 0].sum() for v in ok)),
        "ranking": {
            r: {
                "disjoint": float(flips[:, i].mean()),
                "vs_uniform": {
                    o: paired(gains[:, i, t]) for t, o in enumerate(OUTCOMES)
                },
                "vs_old": {
                    o: paired(gains[:, i, t] - gains[:, 0, t])
                    for t, o in enumerate(OUTCOMES)
                },
            }
            for i, r in enumerate(RANKS)
        },
    }


def run(n):
    rows = read()
    jobs = [t for t, _ in map(json.loads, INDEX.read_text().splitlines()[1:])]
    with (
        TemporaryDirectory(dir="runs/g103") as dst,
        patch.multiple(
            bank, settings=settings, labels=extend, FIELDS=FIELDS, FOLDER=Path(dst)
        ),
        ThreadPoolExecutor(n) as pool,
    ):
        results = list(pool.map(replay, zip(jobs, rows, strict=True)))
    summary = {
        t: study(
            [
                y
                for x, y in zip(rows, results, strict=True)
                if t in ("both", x["hero"], x["room"])
            ]
        )
        for t in ("both", *HEROES, "boss", "monster", "elite")
    }
    out = {
        "source": digest(Path(__file__)),
        "index": digest(INDEX),
        "scorer": digest(Path("joyrm/paired103.py")),
        "stats": summary,
    }
    Path("results/graph103-counter.json").write_text(encode(out) + "\n")
    print(summary["both"]["valid"])


if __name__ == "__main__":
    run(int(sys.argv[1]))
