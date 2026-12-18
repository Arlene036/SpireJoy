"""Check if moving toward the directed prior pays in the actual training forks."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from g6_run import graph
from g8_data import mix
from g15_collect import DATA, ROLES, TRAIN, digest, read, select, write
from g15_data import LABELS
from g15_model import signal


def attribution(role):
    out = defaultdict(Counter)
    targets = graph()["targets"]
    for s in TRAIN:
        f = DATA / f"{role}-{s}.gz"
        g = read(f)[0]
        labels = json.loads((LABELS / f"{role}-{s}.json").read_text())
        if labels["g"] != digest(f):
            raise ValueError("unpaired fork")
        roots = select(g, role, s)
        for p, (i, _, _, raw, x, _) in zip(g["picks"], g["kg"], strict=True):
            if i not in roots:
                continue
            source = "targeted" if i == roots[0] else "random"
            b = np.asarray(labels["roots"][str(i)])
            prior = signal(np.array(x))
            prob = np.exp(mix(raw))
            idx = [
                j
                for j, (kind, v) in enumerate(p[2])
                if kind == 17 and str(v) in targets
            ]
            for u, v in combinations(idx, 2):
                a, c = sorted([u, v], key=lambda j: -prior[j])
                if prior[a] - prior[c] < 1.0e-5:
                    continue
                where = "aligned" if raw[a] > raw[c] else "opposed"
                closeness = "near" if abs(raw[a] - raw[c]) <= 1.5 else "far"
                d = b[:, a] - b[:, c]
                old, new = d[:, 1:].mean(0)
                for k in (
                    "all",
                    source,
                    where,
                    where + "_" + source,
                    where + "_" + closeness,
                    closeness,
                ):
                    out[k].update(
                        pairs=1,
                        streams=len(d),
                        win_diff=int(d[:, 0].sum()),
                        mean_diff_sum=new,
                        positive=int(new > 0),
                        negative=int(new < 0),
                        previous_positive=int(old > 0),
                        previous_negative=int(old < 0),
                        rank_push=new
                        * (0.5 + 0.25 * len(prob) * (prob[a] + prob[c]))
                        * (prior[a] - prior[c]),
                    )
    return out


if __name__ == "__main__":
    write(Path("results/graph15-association.json"), {h: attribution(h) for h in ROLES})
