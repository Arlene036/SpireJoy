"""A fixed terminal readout for JoyRM 17. Only previous simulated wins calibrate it."""

import json
from pathlib import Path

import numpy as np

from g16_overlap import PACKAGE
from g21_collect import FRESH, ROLES, TRAIN, digest, write
from g21_collect import OUT as PREV
from g21_data import validate

SCORES = Path("results/graph22-calibration.json")
ARMS = ("win", "standard", "guide")
POWER = 4
FLOOR = 0.02


def utility(won, reward, reference):
    """Score a win by its probability of outranking four past wins of this hero."""
    w, r = np.broadcast_arrays(np.asarray(won), np.asarray(reward, dtype=float))
    ref = np.asarray(reference, dtype=float)
    if (
        ref.ndim != 1
        or not len(ref)
        or not np.isfinite(ref).all()
        or ref.min() < 0.1
        or ref.max() > 1
        or np.any(np.diff(ref) < 0)
    ):
        raise ValueError("invalid calibration")
    if (
        not np.isin(w, [0, 1]).all()
        or not np.isfinite(r).all()
        or np.any((r < 0.1 * w) | (r > w))
    ):
        raise ValueError("invalid reward")
    # For each independent draw from the empirical distribution break ties fairly.
    f = (ref.searchsorted(r, "left") + ref.searchsorted(r, "right")) / (2 * len(ref))
    return w * (FLOOR + (1 - FLOOR) * f**POWER)


def scores(y, reference):
    a = np.asarray(y, dtype=float)
    w, r = a[..., 0], a[..., 2]
    return np.stack([w, r, utility(w, r, reference)], axis=-1)


def calibrate():
    validate("fresh")
    p = PREV / "fresh/labels.json"
    rows = json.loads(p.read_text())
    if set(TRAIN) & set(FRESH) or set(rows) != {
        f"{h}-{s}" for h in ROLES for s in FRESH
    }:
        raise ValueError("calibration overlap")
    out = {
        "model": digest(PACKAGE),
        "source": digest(p),
        "power": POWER,
        "floor": FLOOR,
    }
    for h in ROLES:
        prior = [
            r
            for s in FRESH
            for a in rows[f"{h}-{s}"]["roots"].values()
            for sample in a
            for w, _, r in sample
            if w
        ]
        out[h] = sorted(prior)
    write(SCORES, out)
    return out


if __name__ == "__main__":
    q = calibrate()
    for name in ROLES:
        print(name, len(q[name]), np.quantile(q[name], [0.25, 0.5, 0.75, 0.95]))
