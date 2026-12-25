"""Fixed-panel accounting for direct graph preference, learned residual and raw ordering."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_fit import features
from g15_model import signal
from g21_collect import OUT, ROLES, write
from g21_run import relation
from kg_panel import fixed


def gap(counter, direct, raw, actual):
    """All three cards are mapped. The top raw action is held fixed for the comparison."""
    i = int(raw.argmax())
    if i == 3:
        counter["skip"] += 1
        return
    best = float(max(direct))
    if best - min(direct) < 1e-5:
        counter["flat"] += 1
        return
    if direct[i] >= best - 1e-5:
        counter["already_top"] += 1
        return
    counter["opposed"] += 1
    j = int(np.argmax(raw[:3] + direct))
    k = int(np.argmax(actual))
    if k == 3:
        raise ValueError("skip changed")
    counter["direct_flip" if j != i else "direct_short"] += 1
    counter["full_flip" if k != i else "full_short"] += 1
    counter["full_top"] += int(direct[k] >= best - 1e-5)
    counter["different_due_to_residual"] += int(j != k)
    counter["residual_veto"] += int(j != i and k == i)
    counter["residual_rescue"] += int(j == i and k != i)
    counter["weaker_support"] += int(direct[k] < direct[i] - 1e-5)


def audit(z, arms, weight):
    counts = {h: {k: Counter() for k in arms} for h in ROLES}
    targets = graph()["targets"]
    n = 0
    for i, (h, _, _, r, deck, _) in enumerate(fixed()):
        opts = r["opts"]
        n += 1
        valid = all(k == 17 and str(v) in targets for k, v in opts[:3])
        if len(opts) != 4 or opts[-1][0] != 18:
            raise ValueError("different panel")
        direct = weight * signal(np.asarray(features(deck, opts, r["act"])))[:3]
        for k, b in arms.items():
            row = counts[h][k]
            row["menus"] += 1
            if not valid:
                row["partial"] += 1
                continue
            raw = z[b][i]
            if k == "guide":
                observed = (z[k][i] - z["learned"][i])[:3]
                np.testing.assert_allclose(
                    observed - observed[0], direct - direct[0], atol=2e-5
                )
            gap(row, direct, raw, z[k][i])
    if not all(len(v) == n for v in z.values()):
        raise ValueError("different number of fixed contexts")
    return counts


def main(initial):
    arms = {"parent": "parentOff", "soft": "softOff"}
    if not initial:
        arms["guide"] = "off"
    folder = OUT / "initial" if initial else OUT
    z = dict(np.load(folder / "fixed.npz"))
    counts = audit(z, arms, relation("parent")["lambda"])
    write(
        Path(
            "results/graph21-initial-gaps.json"
            if initial
            else "results/graph21-gaps.json"
        ),
        counts,
    )
    print(counts)


if __name__ == "__main__":
    main("--initial" in sys.argv)
