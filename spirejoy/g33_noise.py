"""Exploratory split test. The final two streams never participate in ordering."""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g33_design import OUT
from g33_fixed import best, interval, prob
from g33_probe import lock


def pick(series, selection, low):
    order = series[:selection, :, 0]
    i = best(order.mean(axis=0))
    if i is None or not low[i]:
        return None
    if selection == 3 and not all(best(q) == i for q in order):
        return None
    return i


def screen(entries, selection):
    x = []
    skipped = 0
    for m in entries:
        y = np.array(m["values"])
        i = pick(y, selection, prob(np.array(m["logits"])) < 0.01)
        if i is None:
            continue
        t = np.argmax(m["logits"])
        test = y[3:].mean(axis=0)
        gap = test[i] - test[t]
        skipped += int(m["opts"][i][0] == 18)
        x.append([*gap, gap[0] - 0.5 * (gap[1] + gap[3]), int(best(test[:, 0]) == i)])
    return {
        "selected": len(x),
        "skip": skipped,
        "positive": sum(float(v[0]) > 1e-8 for v in x),
        "holds": sum(int(v[-1]) for v in x),
        **{
            k: interval([v[j] for v in x])
            for j, k in enumerate(["return", "joy", "act1", "won", "milestones"])
        },
    }


def main():
    ds = json.loads((OUT / "panel.json").read_text())
    if any(ds[k] != v for k, v in lock().items()):
        raise ValueError("stale panel")
    out = {"source": lock()}
    for h in HEROES:
        out[h] = {
            k: screen(ds[h], n)
            for n, k in enumerate(("single", "mean_two", "unanimous_three"), 1)
        }
        for k, r in out[h].items():
            print(h, k, r["selected"], r["positive"], r["holds"], r["return"])
    Path("results/graph33-noise.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
