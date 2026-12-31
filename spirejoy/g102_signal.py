"""Check whether the original winning actions survive fresh continuation noise."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

from g26_eval import encode
from g53_screen import execute
from g102_frontier import BASE, bank, jobs, path, settings, stamp, summarize
from v8_collect import digest

OFFSET = 17001023
N = 16


def resample(c, e):
    return execute(c, dict(e, SPIRE_STREAM=str(int(e["SPIRE_STREAM"]) + OFFSET)))


def selection(y):
    w, j = y[:, :, :2].mean(0).T

    def best(v):
        return np.flatnonzero(v >= v.max() - 1e-7).tolist()

    return {"J": best(j), "joint": best(w + j)}


def confirm(first, extra):
    if not (extra.shape == (N, first.shape[1], 7) and extra[:, :, 6].all()):
        raise ValueError("incomplete recheck")
    selected = selection(first)
    delta = {}
    for label, choice in selected.items():
        w, j = extra[:, choice, :2].mean((0, 1))
        delta[label] = [float(w), float(j)]
    return {
        "selected": selected,
        "again": selection(extra),
        "win_counts": extra[:, :, 0].sum(0).astype(int).tolist(),
        "held": delta,
    }


def one(entry):
    history, job = entry
    b, t, won, task = job
    p = path(task)
    original = BASE / "frontier" / p.name
    with np.load(original) as z:
        first = z["returns"]
        counts = summarize(first)
        if not counts["won_split"]:
            return None
        bank.collect(task)
        with np.load(p) as y:
            for field in z.files:
                if field not in ("a", "sample", "returns") and not np.array_equal(
                    z[field], y[field]
                ):
                    raise ValueError(("changed input or policy", field))
            info = confirm(first, y["returns"])
        return dict(
            info,
            boss=b,
            cut=t,
            hero=task[1],
            history=history,
            prefix_win=won,
            flip=counts["flip"],
        )


def main(n):
    folder = BASE / "signal"
    folder.mkdir(exist_ok=True)
    tasks = list(jobs())
    ids = list(dict.fromkeys(r[-1][2] for r in tasks))
    indexed = [(ids.index(r[-1][2]) + 1, r) for r in tasks]
    with (
        patch.multiple(
            bank, FOLDER=folder, REPS=N, settings=settings, path=path, execute=resample
        ),
        ThreadPoolExecutor(n) as pool,
    ):
        data = [r for r in pool.map(one, indexed) if r is not None]
    out = {
        "source": digest(Path(__file__)),
        "original": digest(Path("results/graph102-frontier.json")),
        "actor": stamp("cold"),
        "n": N,
        "offset": OFFSET,
        "checks": data,
    }
    Path("results/graph102-signal.json").write_text(encode(out) + "\n")
    print(len(data), sum(t["flip"] for t in data))


if __name__ == "__main__":
    main(int(sys.argv[1]))
