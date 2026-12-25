"""Out-of-stream checks on the signal used for ranking. No policy training.

Use one continuation to break ties and the other to score it, then swap.
No access to option identities, model predictions or KG fields. Measure the
increment of the joy tie-breaker over selecting any winner, not the gain
from knowing in advance which action wins on the first stream.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from g21_collect import OUT, ROLES, digest, write
from g21_data import validate


def maximum(x):
    top = (x == max(x)).astype(float)
    return top / top.sum()


def paired(costs):
    values = np.asarray(costs, dtype=float)[:, :, [0, 2]]
    if values.shape[0] != 2 or not np.isfinite(values).all():
        raise ValueError("invalid stream")
    w = values[:, :, 0]
    if not np.array_equal(w == 1, values[:, :, 1] > 0) or not np.isin(w, [0, 1]).all():
        raise ValueError("invalid payout")
    for source in range(2):
        a, b = values[source], values[1 - source]
        base = maximum(a[:, 0])
        tie = maximum(a[:, 1])
        if any(tie[base == 0]):
            raise ValueError("preference without win")
        # uniform over the exact ties; no random tie breaker.
        eligible = bool(a[:, 0].sum() >= 2 and not np.array_equal(tie, base))
        yield (
            eligible,
            np.stack([base @ b - b.mean(0), (tie - base) @ b, (tie - base) @ a]),
        )


def bootstrap(rows):
    if not rows:
        return {"openings": 0}
    m = np.stack([np.mean(v, axis=0) for v in rows.values()])
    sample = np.random.default_rng(2171).integers(len(m), size=(5000, len(m)))
    return {
        "openings": len(m),
        "directions": sum(len(s) for s in rows.values()),
        "mean": m.mean(0).tolist(),
        "ci95": np.quantile(m[sample].mean(1), [0.025, 0.975], axis=0).tolist()
        if len(m) > 1
        else None,
    }


def summarize(labels, h):
    all_cases, ties = defaultdict(list), defaultdict(list)
    for key, g in labels.items():
        if not key.startswith(h + "-"):
            continue
        for matrix in g["roots"].values():
            for eligible, x in paired(matrix):
                all_cases[key].append(x)
                if eligible:
                    ties[key].append(x)
    return {"all": bootstrap(all_cases), "choice_between_wins": bootstrap(ties)}


def main(name):
    validate(name)
    src = OUT / name / "labels.json"
    labels = json.loads(src.read_text())
    out = {
        "source": digest(src),
        "rows": [
            "winner_minus_uniform_other_stream",
            "joy_minus_winner_other_stream",
            "joy_minus_winner_same_stream",
        ],
        "columns": ["W", "R"],
    }
    for h in ROLES:
        out[h] = summarize(labels, h)
        t = out[h]["choice_between_wins"]
        print(
            name,
            h,
            t["openings"],
            t["directions"],
            np.round(t["mean"], 5).tolist(),
            np.round(np.array(t["ci95"])[:, 1, :], 5).tolist(),
        )
    write(Path(f"results/graph21-transfer-{name}.json"), out)


if __name__ == "__main__":
    for arm in sys.argv[1:] or ["start", "fresh", "winfresh", "base"]:
        main(arm)
