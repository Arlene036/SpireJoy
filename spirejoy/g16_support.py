"""Apply the exact training support signal to paired-context and graph deletion checks."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from g7_fit import features
from g15_model import signal
from g16_run import ROLES, write


def signed_margin(z, support, pairs):
    # Keep the reward menu identical. A vote requires that the two decks
    # strictly reverse the relative support of two mapped offers.
    wins = Counter()
    for i, j, _, _ in pairs:
        votes = []
        for a, b in combinations(range(3), 2):
            d = support[[i, j], a] - support[[i, j], b]
            if not np.isfinite(d).all() or d[0] * d[1] >= 0:
                continue
            votes.append(np.sign(d[0]) * (z[i, a] - z[i, b] - z[j, a] + z[j, b]))
        if votes:
            v = float(np.mean(votes))
            wins.update(
                eligible=1, positive=int(v > 1e-4), negative=int(v < -1e-4), sum=v
            )
    return wins


def evaluate(menus, scores, ix, pairs, comparisons):
    from g6_run import graph

    targets = graph()["targets"]
    values = []
    for deck, opts, act in menus:
        v = signal(features(deck, opts, act))
        values.append(
            [
                t if k == 17 and str(n) in targets else np.nan
                for (k, n), t in zip(opts, v, strict=True)
            ]
        )
    support = np.asarray(values)
    result = {}
    for hero in ROLES:
        shifts = {}
        for a, b in comparisons:
            s = Counter()
            for i in ix[hero]:
                u, v = scores[a][i].argmax(), scores[b][i].argmax()
                if u == v:
                    continue
                d = support[i, u] - support[i, v]
                s.update(
                    changed=1,
                    toward=int(d > 1e-5),
                    away=int(d < -1e-5),
                    tied=int(abs(d) <= 1e-5),
                    skip=int(u == 3 or v == 3),
                    unknown_card=int(not np.isfinite(d) and u != 3 and v != 3),
                )
            shifts[a + "-" + b] = {
                "picks": s,
                "paired_change": signed_margin(
                    scores[a] - scores[b], support, pairs[hero]
                ),
            }
        result[hero] = {
            "context": {
                k: signed_margin(z, support, pairs[hero]) for k, z in scores.items()
            },
            "difference": shifts,
        }
    write(Path("results/graph16-direction.json"), result)
