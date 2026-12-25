"""Diagnostic only. Separate an alternative that wins once from repeatable utility."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g21_collect import ROLES, TRAIN, write
from g22_data import SAMPLES
from g22_data import validate as verify
from g22_reward import SCORES, scores
from g22_signal import cluster
from g24_batches import targets as before
from g24_batches import weights
from g24_data import DATA, OUT, groups, validate
from g24_routes import Pulse, high, preferences, receipt
from g25_credit import continuation, targets


def rescues(file, h, ref, cal, registry, links, pulse):
    def lookup(o):
        return registry["targets"].get(str(o[1])) if o[0] == 17 else None

    totals = Counter()
    saved = set()
    for menu, a, u, ds, sub in groups(file):
        name = lookup(menu[2][a])
        i = str(menu[-1])
        src = ref[i][a]
        if ds != src[1] or u["won"] != bool(src[0][0]):
            raise ValueError("misordered root")
        if not ds:
            continue
        pos = ds[1]
        p, _, options = sub[pos]
        v = scores(src[2][str(pos)][1], cal)
        related = preferences(u, name, links, lookup)[pos][2]
        if [int(b["won"]) for b in options] != v[:, 0].tolist():
            raise ValueError("misaligned second move")
        if u["won"] or not v[:, 0].any():
            continue
        row = Counter(rescued=1, linked_offer=int(bool(related)))
        for j, g in enumerate(options):
            if not g["won"]:
                continue
            achieved = high(g, pulse)
            co, transfer = receipt(g, name, related[j]) if j in related else (0, 0)
            row.update(
                winning_branches=1,
                high_branches=achieved,
                linked_wins=int(j in related),
                linked_highs=int(j in related) * achieved,
                coplays=co,
                transfers=transfer,
                skip_wins=int(p[2][j][0] == 18),
            )
        for key, val in list(row.items()):
            if key not in ("rescued", "linked_offer"):
                row["any_" + key] = int(bool(val))
        totals.update(row)
        saved.add(i)
    totals["menus_with_rescue"] = len(saved)
    totals["openings_with_rescue"] = int(bool(saved))
    return totals


def decision(matrix):
    """First-order ranking push at zero movement, with uniform tie breaking."""
    a = matrix.sum(axis=1) - matrix.sum(axis=0)
    mask = np.isclose(a, a.max(), rtol=0, atol=1e-12)
    return mask.astype(float) / mask.sum()


def panel():
    validate()
    verify()
    raw = json.loads((OUT / "returns.json").read_text())
    labels = json.loads((SAMPLES / "train.json").read_text())
    ref = json.loads(SCORES.read_text())
    counts = {h: Counter() for h in ROLES}
    old, new, other = {}, {}, {}
    for j, h in enumerate(ROLES):
        c = counts[h]
        for s in TRAIN:
            tag = f"{h}-{s}"
            menus = raw[tag]
            if len(menus) != 2 or menus.keys() != labels[tag].keys():
                raise ValueError("incomplete control")
            for i, rows in menus.items():
                key = ((j, s), int(i))
                a, a2 = before(rows, ref[h], 1)
                b, b2 = targets(rows, ref[h], 1)
                if (
                    a2.keys() != b2.keys()
                    or not np.array_equal(a[0], b[0])
                    or any(not np.array_equal(v, b2[k]) for k, v in a2.items())
                ):
                    raise ValueError("unmatched target")
                old[key], new[key] = a, b
                x = scores(labels[tag][i], ref[h])
                if x.shape != (8, len(rows), 3):
                    raise ValueError("missing suffixes")
                other[key] = x[4:].mean(0)
                greedy, _q, w, _u = continuation(rows, ref[h]).T
                c.update(
                    menus=1,
                    actions=len(rows),
                    greedy_losses=int((greedy == 0).sum()),
                    rescued_by_target=int(((greedy == 0) & (w > 0)).sum()),
                    winning_at_risk=int(((greedy == 1) & (w < 1)).sum()),
                    none_win=int(not greedy.any()),
                    recoverable=int(not greedy.any() and w.any()),
                    initial_quality=int(a[1].any()),
                    revised_quality=int(b[1].any()),
                    quality_flips=int(np.sum((a[1] > 0) & (b[1].T > 0))),
                    quality_pairs_before=int((a[1] > 0).sum()),
                    quality_pairs_after=int((b[1] > 0).sum()),
                )
    return raw, ref, counts, weights(old, 0.7)[0], weights(new, 0.7)[0], other


def main():
    raw, ref, counts, old, new, other = panel()
    reg = graph()
    edges = {k: set().union(*v) for k, v in reg["sources"].items()}
    result = {"columns": ["W", "raw_rule", "U"]}
    for j, h in enumerate(ROLES):
        pulse = Pulse(h)
        c = counts[h]
        groups_ = []
        for s in TRAIN:
            block = []
            tag = f"{h}-{s}"
            c.update(
                rescues(DATA / (tag + ".gz"), h, raw[tag], ref[h], reg, edges, pulse)
            )
            for i in raw[tag]:
                k = (j, s), int(i)
                a, b = decision(old[k]), decision(new[k])
                c["push_changed"] += int(not np.array_equal(a, b))
                block.append(
                    np.array([a - 1 / len(a), b - 1 / len(b), b - a]) @ other[k]
                )
            groups_.append(np.mean(block, axis=0))
        if c["rescued_by_target"] != c["rescued"]:
            raise ValueError("unmatched saved win")
        result[h] = {
            "counts": c,
            **{
                key: cluster(t)
                for key, t in zip(
                    ["guide_vs_uniform", "credit_vs_uniform", "credit_guide"],
                    np.swapaxes(groups_, 0, 1),
                    strict=True,
                )
            },
        }
        print(h, dict(c), result[h]["credit_guide"], flush=True)
    write(Path("results/graph25-signal.json"), result)


if __name__ == "__main__":
    main()
