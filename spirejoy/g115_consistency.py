"""Does a single observed terminal advantage survive a second continuation?"""

import json
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g115_decisions import RESULT, SIZE, START, collect
from v8_collect import digest

OUT = Path("results/graph115-consistency.json")


def best(y):
    # Do not break ties by action order.
    top = y == y.max()
    return top / top.sum()


def held(y):
    """Select a distribution on one independent continuation and score on the other."""
    if (
        y.ndim != 3
        or y.shape[0] != 2
        or y.shape[2] != 5
        or y.shape[1] < 2
        or not np.isfinite(y).all()
    ):
        raise ValueError("expected two complete continuation matrices")
    w, j, late, reward, next3 = y.transpose(2, 0, 1)
    if not np.allclose((w + late) / 2, reward):
        raise ValueError("unexpected signal")
    scores = {"mean": (w + j) / 2, "late": reward}
    result = {}
    laws = {}
    for k, z in scores.items():
        p = np.stack([best(v) for v in z])
        laws[k] = p
        # Uniform on all legal options, including skip, is the within-state reference.
        d = p - 1 / p.shape[1]
        result[k] = {
            "observed_gain": float((d * z).sum() / 2),
            "held_gain": float((d * z[::-1]).sum() / 2),
            "held_three": float((d * next3[::-1]).sum() / 2),
            "held_j": float((d * j[::-1]).sum() / 2),
            "agreement": float(p[0] @ p[1]),
            "chance": 1 / p.shape[1],
        }
    cross = np.abs(laws["mean"] - laws["late"]).sum() / 4
    result["contrast"] = {
        "tv": float(cross),
        **{k: result["late"][k] - result["mean"][k] for k in ("held_j", "held_three")},
    }
    return result


def report():
    source = json.loads(RESULT.read_text())
    meta = source["meta"]
    result = {"source": digest(RESULT), "script": digest(Path(__file__))}
    for h in HEROES:
        data = [collect((h, s, meta)) for s in range(START, START + SIZE)]
        rows = [
            held(np.asarray(row["outcomes"])) for row in data if row["status"] == "ok"
        ]
        if not rows or len(rows) != source[h]["eligible"]:
            raise ValueError("mismatched draft interventions")
        result[h] = {
            "n": len(rows),
            **{
                group: {k: paired([row[group][k] for row in rows]) for k in first}
                for group, first in rows[0].items()
            },
        }
    return result


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
