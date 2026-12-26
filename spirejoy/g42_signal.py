"""Does picking the highest-J action on one stream transfer to other streams?

A fixed older actor finishes every option. The diagnostic is independent of
Scratch 42 training, and is not a label or an estimate of policy win rates.
"""

import json

import numpy as np

from g26_eval import HEROES
from g35_challenge import interval
from g40_design import OUT
from g40_menus import lock
from g42_report import save


def spread(x):
    return np.asarray(x) - np.mean(x, axis=1, keepdims=True)


def signal(v):
    """One row per independent stream. Average over ties without picking the first offer."""
    if v.ndim != 3 or v.shape[0] != 4 or v.shape[-1] != 7 or not np.isfinite(v).all():
        raise ValueError("expected four finite continuations per option")
    j = v[:, :, 2]
    p = (j == j.max(axis=1, keepdims=True)).astype(float)
    p /= p.sum(1, keepdims=True)

    def value(x):
        d = spread(x)
        return float((p * (d.sum(0) - d) / 3).sum(1).mean())

    return {
        "same_J": float((p * spread(j)).sum(1).mean()),
        "other_J": value(j),
        "other_floor": value(v[:, :, 6]),
        "other_act1": value(v[:, :, 3]),
        "other_win": value(v[:, :, 5]),
        "best_agreement": float(((p.sum(0) - p) * p / 3).sum(1).mean()),
        "uniform_agreement": 1 / v.shape[1],
    }


def summarize(rows):
    values = [np.asarray(r["values"])[1:] for r in rows]
    gaps = [signal(v) for v in values]
    return {
        "menus": len(gaps),
        "options": sum(v.shape[1] for v in values),
        "all_wins": int(sum(v[:, :, 5].sum() for v in values)),
        "metrics": {k: interval([r[k] for r in gaps]) for k in gaps[0]},
    }


def main():
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in lock().items()):
        raise ValueError("different continuations")
    save("-signal", {h: summarize(panel[h]) for h in HEROES})


if __name__ == "__main__":
    main()
