"""What actually happens when the parent and highest graph support disagree?"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g15_collect import DATA, ROLES, read, select, write
from g15_model import signal
from g16_analysis import interval
from g16_data import records


def dispute(raw, support, valid):
    base = int(np.argmax(raw))
    if not valid[base]:
        return "outside", None
    high = support[valid].max()
    if high <= 0 or support[base] >= high - 1e-6:
        return "tie_or_agree", None
    winners = valid & (support >= high - 1e-6)
    weights = winners / winners.sum()
    weights[base] -= 1.0
    return "strict", weights


def decompose(prices, delta):
    # Keep each stream paired. Split the mean R difference into its contribution
    # on joint wins and on cases where only one side won.
    (parent,) = np.flatnonzero(delta < 0)
    dw = prices[:, :, 2] - prices[:, parent : parent + 1, 2]
    both = prices[:, :, 0] * prices[:, parent : parent + 1, 0]
    weights = np.maximum(delta, 0)
    common = (dw * both @ weights).mean()
    return np.array([common, (dw @ weights).mean() - common, (both @ weights).mean()])


def main():
    totals = defaultdict(Counter)
    by_start = defaultdict(lambda: defaultdict(lambda: np.zeros(14)))
    for (h, s), _, groups in records("graph"):
        hero = ROLES[h]
        g = read(DATA / f"{hero}-{s}.gz")[0]
        roots = select(g, hero, s)
        for p, (i, _, _, raw, x, _) in zip(g["picks"], g["kg"], strict=True):
            if i not in groups:
                continue
            support = signal(np.array(x))
            valid = np.array(
                [k == 17 and str(v) in graph()["targets"] for k, v in p[2]]
            )
            verdict, delta = dispute(np.array(raw), support, valid)
            keys = (hero, "pooled", "targeted" if i == roots[0] else "random_remaining")
            for k in keys:
                totals[k].update([verdict])
                by_start[k].setdefault(s, np.zeros(14))
            if delta is None:
                continue
            a, b = groups[i]
            y = np.stack([a[:2].mean(0), a[2:].mean(0), b.mean(0)])[:, :, [0, 2]]
            margins = delta @ y
            first, original, graph_next = margins
            mixed = 0.5 * (first + graph_next)
            share = decompose(np.concatenate([a[:2], b]), delta)
            np.testing.assert_allclose(share[:2].sum(), mixed[1], atol=1e-9)
            for k in keys:
                totals[k].update(
                    positive=int(mixed[1] > 1e-7),
                    negative=int(mixed[1] < -1e-7),
                    same=int(abs(mixed[1]) <= 1e-7),
                )
                by_start[k][s] += np.r_[
                    1,
                    mixed,
                    0.5 * (first + original),
                    original,
                    graph_next,
                    graph_next - original,
                    share,
                ]
    output = {
        "design": "Highest direct support (ties averaged) minus parent top on same simulated menu, strict disagreements among mapped cards. Paired bootstrap by opening, pooling heroes within seed.",
        "columns": [
            "training W",
            "training R17",
            "ordinary W",
            "ordinary R17",
            "last two ordinary W",
            "last two ordinary R17",
            "last two guided W",
            "last two guided R17",
            "interaction W",
            "interaction R17",
            "R17 contribution joint wins",
            "R17 contribution discordant wins",
            "fraction joint wins",
        ],
        "counts": totals,
        "effects": {k: interval(list(x.values())) for k, x in by_start.items()},
    }
    write(Path("results/graph16-disputes.json"), output)
    for k, v in totals.items():
        print(k, v, np.round(output["effects"][k], 4)[[0, 1, 9, 10, 11, 12]])


if __name__ == "__main__":
    main()
