"""Read-only exploration audit. No imports from this file in training code."""

import argparse
import json
from collections import Counter, defaultdict
from math import fsum
from statistics import median

import numpy as np

from axis_rollout import OPENINGS, SOURCES
from effect_rules import load_vocab
from prism_forks import MAX_PROB
from relay_cache import ROOT, manifest, paths
from stride_coverage import names
from v5_report import CARDS
from v9_collect import ROLES, digest, read


def tie_cost(p, j):
    """Minimum forward KL(p || q) to put option j in a tie for the lead.

    At the optimum, all options violating q[k] <= q[j] are pooled at
    their mean with j. The probabilities of other options stay fixed.
    This is a local geometric distance, not a constraint on any one row.
    """
    if not (0 <= j < len(p) and all(0 < v <= 1 for v in p) and abs(fsum(p) - 1) < 1e-8):
        raise ValueError("invalid probability vector")
    group = [float(p[j])]
    for v in sorted((float(v) for i, v in enumerate(p) if i != j), reverse=True):
        if v <= fsum(group) / len(group):
            break
        group.append(v)
    mean = fsum(group) / len(group)
    return max(0.0, float(sum(x * np.log(x / mean) for x in group)))


def audit(label, role, vocab, source):
    counts = Counter()
    cards = defaultdict(list)
    for s in OPENINGS:
        files, cache = paths(label, role, s)
        (g,) = read(files[0])
        with np.load(cache, allow_pickle=False) as d:
            if d["stamp"].tolist() != source + list(map(digest, files)):
                raise ValueError("changed source")
            begin = np.r_[0, np.cumsum(d["n"])]
            logits, act = d["logit"].astype(float), d["action"]
            routes = d["route"]
            menus = {
                int(dindex): j for j, dindex in enumerate(d["idx"]) if routes[j] == 0
            }
        for _, _, opts, a, i in g["picks"]:
            if len(opts) < 2:
                continue
            t = menus.pop(i)
            z = logits[begin[t] : begin[t + 1]]
            if len(z) != len(opts) or act[t] != a:
                raise ValueError("menu mismatch")
            p = np.exp(z - z.max())
            p /= p.sum()
            counts.update(
                menus=1,
                options=len(p),
                rare=int((p < MAX_PROB).sum()),
                rare_selected=int(p[a] < MAX_PROB),
                deviations=int(z.argmax() != a),
            )
            menu = names(vocab, opts)
            for k in set(menu.values()).intersection(CARDS[role]):
                positions = [j for j, v in menu.items() if v == k]
                j = max(positions, key=lambda j: p[j])
                cards[k].append(
                    (
                        float(p[positions].sum()),
                        tie_cost(p, j),
                        menu.get(z.argmax()) == k,
                        menu.get(a) == k,
                        g["won"],
                    )
                )
        if menus:
            raise ValueError("missing draft")
    by_card = {}
    for k in CARDS[role]:
        rows = cards[k]
        if rows:
            ps, kl, top, selected, won = zip(*rows, strict=True)
            by_card[k] = {
                "offered": len(ps),
                "median_p": median(ps),
                "median_tie_kl": median(kl),
                "greedy": sum(top),
                "sampled": sum(selected),
                "samples_in_wins": sum(
                    m and w for m, w in zip(selected, won, strict=True)
                ),
            }
    return {"all": counts, "observed": by_card}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=SOURCES)
    a = cli.parse_args()
    source = manifest(a.label)
    vocab = load_vocab()
    d = {k: audit(a.label, k, vocab, source) for k in ROLES}
    (ROOT / f"coverage-{a.label}.json").write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    for k, r in d.items():
        print(k, r["all"])
        for card, b in r["observed"].items():
            print(card, *[round(x, 4) for x in b.values()])
