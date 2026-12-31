"""Separate noisy action labels from failure to transfer them into the Build tower."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g118_bank import BASE, FIELDS, REPS, rows
from g118_train import reward, teacher
from v8_collect import digest

OUT = Path("results/graph118-split.json")
TAGS = ("terminal", "upstream")
METRICS = ("return", "local", "stage", "J")


def probe(row, kind, tau):
    """Leave two streams out. Compute both orientations, cluster by opening."""
    p = row["ps"][1]
    results = row["results"]
    if results.shape != (REPS, len(p), len(FIELDS)) or REPS != 4:
        raise ValueError("need four complete continuations per action")
    trials = []
    for left in combinations(range(REPS), 2):
        right = sorted(set(range(REPS)) - set(left))
        x = results[list(left)]
        y = results[right]
        a, b = [reward({"results": z}, kind) for z in (x, y)]
        q = teacher(p, a, tau)
        alt = teacher(p, b, tau)
        # Explicit alternative with a uniform prior, never a training target.
        u = teacher(np.full_like(p, 1 / len(p)), a, tau)
        trials.append(
            {
                "fit": float((q - p) @ a),
                "held": float((q - p) @ b),
                "uniform_prior_held": float((u - p) @ b),
                "centered_product": float(np.mean((a - a.mean()) * (b - b.mean()))),
                "tv": float(abs(q - p).sum() / 2),
                "agreement": int(q.argmax() == alt.argmax()),
                "flip": int(q.argmax() != p.argmax()),
                **{
                    m: float((q - p) @ y[:, :, FIELDS.index(m)].mean(0))
                    for m in METRICS
                },
            }
        )
    return {k: float(np.mean([t[k] for t in trials])) for k in trials[0]}


def report():
    scale = {k: json.loads((BASE / k / "draft.json").read_text())["tau"] for k in TAGS}
    out = {
        "source": digest(Path(__file__)),
        "train_code": digest(Path("g118_train.py")),
        "scale": scale,
        "data": digest(BASE / "hold/complete.json"),
        "resample_unit": "one opening after averaging all six 2:2 splits",
    }
    panel = list(rows("hold"))
    for h in HEROES:
        out[h] = {}
        for act in (1, 2):
            menus = [r for r in panel if r["hero"] == h and r["act118"] == act]
            if not menus or len({r["opening"] for r in menus}) != len(menus):
                raise ValueError("opening not unique")
            cell = {"menus": len(menus)}
            for k in TAGS:
                values = [probe(r, k, scale[k]) for r in menus]
                cell[k] = {m: paired([v[m] for v in values]) for m in values[0]}
            out[h][str(act)] = cell
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
