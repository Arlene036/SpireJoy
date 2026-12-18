"""Compute the exact upper envelope of the direct prior for each observed menu.

This diagnostic holds the weights, deck and menu fixed. It cannot forecast the
trajectory after a switch. Endpoint ties count as possible, an optimistic bound.
"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g11_eval import wait_for
from g15_model import signal
from g15_run import EXTRA, OUT, ROLES, TEST, config, read, write
from kg_report import load_vocab


def threshold(scores, strength, index):
    lo, hi = 0.0, float("inf")
    for j, score in enumerate(scores):
        margin = score - scores[index]
        slope = strength[index] - strength[j]
        if slope > 0:
            lo = max(lo, margin / slope)
        elif slope < 0:
            hi = min(hi, margin / slope)
        elif margin > 0:
            return None
    return float(lo) if lo <= hi else None


def stats(role, seeds):
    targets = graph()["targets"]
    vocab = load_vocab()
    weight = config("guide")["lambda"]
    result = defaultdict(Counter)
    for seed in seeds:
        f = OUT / "guide" / f"{role}-{seed}.gz"
        wait_for(f)
        (g,) = read(f)
        for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
            actions = p[2]
            names = defaultdict(list)
            known = []
            for i, (kind, t) in enumerate(actions):
                if kind == 17:
                    names[vocab[t][1].removesuffix("_CARD")].append(i)
                    if str(t) in targets:
                        known.append(i)
            score = np.array(z)[known]
            power = signal(np.array(x))[known]
            for key, options in names.items():
                c = result[key]
                c["offered"] += 1
                idx = [known.index(j) for j in options if j in known]
                if idx:
                    c["linked"] += int(max(power[idx]) > 0)
                    c["max_support"] += int(
                        max(power[idx]) > 0 and max(power[idx]) == max(power)
                    )
                if p[3] in options:
                    c["taken"] += 1
                elif not idx:
                    c["unmapped"] += 1
                elif actions[p[3]][0] == 18:
                    c["skip"] += 1
                elif p[3] not in known:
                    c["outside"] += 1
                else:
                    limits = [threshold(score, power, i) for i in idx]
                    valid = [v for v in limits if v is not None]
                    if not valid:
                        c["dominated"] += 1
                    else:
                        c["crossable"] += 1
                        c["within_double"] += int(min(valid) <= weight)
                        c["within_four"] += int(min(valid) <= 3 * weight)
                    c["twice"] += int(int((score + weight * power).argmax()) in idx)
    for c in result.values():
        if c["offered"] != sum(
            c[k]
            for k in ("taken", "unmapped", "skip", "outside", "dominated", "crossable")
        ):
            raise ValueError("unclassified exposure")
    return result


if __name__ == "__main__":
    import sys

    small = "--subset" in sys.argv
    data = {h: stats(h, EXTRA if small else TEST) for h in ROLES}
    write(
        OUT / "frontier.json" if small else Path("results/graph15-margins.json"), data
    )
