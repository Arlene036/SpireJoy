"""Replay the actual training labels with one score input zeroed at a time."""

from collections import Counter, defaultdict
from statistics import mean

import numpy as np

from cadence_rewards import ROOT, load
from cohort_signals import summarize
from joyrm.cadence import CadenceRewardModel, payment
from joyrm.ember import components
from junction_data import write
from wake_rewards import inputs

AXES = {
    "P": "realized",
    "C": "combat",
    "U": "conversion",
    "S": "scaling",
    "E": "recurrence",
    "D": "off_axis",
    "X": "continuity",
    "Y": "flow_score",
}


def rescore(r, omit=None):
    if not r["reward"]:
        return 0.0
    a = [0.0 if k == omit else r[v] for k, v in AXES.items()]
    b = components(*a[:6])[0]
    return payment(b, *a[6:])[1]


def main():
    labels = load()
    judge = CadenceRewardModel()
    records = defaultdict(list)
    groups = defaultdict(list)
    for split, key, i, _, g in inputs():
        r = judge.evaluate(g)
        if not labels[split][key][i] == r["reward"] == rescore(r):
            raise ValueError("recomputed reward differs from training")
        scores = {k: rescore(r, k) for k in AXES}
        if split != "natural":
            if i != len(groups[split, key]):
                raise ValueError("out of sequence")
            groups[split, key].append([r["reward"], *scores.values()])
        if g["won"]:
            values = {k: r["reward"] - v for k, v in scores.items()}
            if any((v > 0 if k == "D" else v < 0) for k, v in values.items()):
                raise ValueError("unexpected direction")
            records[key.split("-")[0]].append(values)
            records["overall"].append(values)
    counts = defaultdict(lambda: defaultdict(Counter))
    for (split, key), rows in groups.items():
        payoffs = np.asarray(rows).reshape(-1, 4, 1 + len(AXES))
        for j, k in enumerate(AXES, 1):
            signal = summarize(
                payoffs[:, :, 0], payoffs[:, :, j], split in ("density", "expanded")
            )
            counts[key.split("-")[0]][k].update(signal)
            counts["overall"][k].update(signal)
    if len(groups) != 160:
        raise ValueError("missing menus")
    out = {}
    for h, data in records.items():
        out[h] = {"wins": len(data)}
        for k in AXES:
            effects = [row[k] for row in data]
            out[h][k] = {
                "changed": sum(abs(v) > 1e-10 for v in effects),
                "mean": mean(effects),
                "labels_flipped": counts[h][k]["label_flips"],
                "disjoint_best": counts[h][k]["disjoint_best"],
                "advantage_flips": counts[h][k]["sign_flips"],
            }
    print(out, flush=True)
    write(ROOT / "credit.json", out)


if __name__ == "__main__":
    main()
