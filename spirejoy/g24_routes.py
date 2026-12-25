"""Diagnostics after sampling. Pulse, double wins and name-level links are never targets."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g5_evidence import key, played
from g6_run import graph
from g11_eval import wait_for
from g15_model import signal
from g21_collect import ROLES, TRAIN, write
from g22_signal import cluster
from g24_data import groups, validate
from g24_sample import DATA, OUT
from kg_report import Pulse, mesh_observe, strip, thin


def high(g, p):
    if not g["won"]:
        return 0
    clean = {k: v for k, v in g.items() if k not in ("fork", "kg")}
    return int(p.target(thin(mesh_observe.strip(strip(clean)))) >= p.reference["cut"])


def receipt(g, x, y):
    """Strict diagnostic of direct transfers. Missing evidence cannot rule out indirect links."""
    if not g["won"] or not {x, y} <= {v[0] for v in g["deck"]}:
        return 0, 0
    receipts = [played(b) for b in g["bosses"].values()]
    return tuple(int(any(key(x, y) in r[j] for r in receipts)) for j in range(2))


def preferences(u, name, links, lookup):
    def related(y):
        return (
            y
            and name
            and y != name
            and (name in links.get(y, set()) or y in links.get(name, set()))
        )

    menus = {}
    for p, y in zip(u["picks"], u["kg"], strict=True):
        if len(p[2]) < 2:
            continue
        delta = p[-1] - u["start"]
        partner = {
            j: lookup(o)
            for j, o in enumerate(p[2])
            if name in y[1] and related(lookup(o))
        }
        score = (len(set(partner.values())), float(signal(np.asarray(y[4])).max()))
        menus[delta] = (len(menus) + 1, len(p[2]), partner, score)
        if len(menus) == 4:
            break
    return menus


def analyze(file, pulse, ref, registry, links, counts):
    def lookup(o):
        return registry["targets"].get(str(o[1])) if o[0] == 17 else None

    by = defaultdict(list)
    for root, a, u, ds, sub in groups(file):
        i = root[-1]
        src = lookup(root[2][a])
        held = preferences(u, src, links, lookup)
        parent, locations, branches = ref[str(i)][a]
        if locations != ds or bool(ds) != bool(held):
            raise ValueError("changed plan")
        counts["roots"] += 1
        if not ds:
            counts["missing"] += 1
            z = [int(u["won"]), high(u, pulse), parent[2], 0, 0, 0, 0, 0]
            by[i].append([z, z])
            continue
        counts["shared" if ds[0] == ds[1] else "different"] += 1
        match = [r[3] for r in held.values() if r[1] == held[ds[0]][1]]
        if held[ds[1]][3] != max(match) or (
            held[ds[0]][3] == max(match) and ds[0] != ds[1]
        ):
            raise ValueError("tiebreak")
        counts.update(
            eligible=1,
            top_ties=int(match.count(max(match)) > 1),
            only_one=int(len(match) == 1),
            strict_link_gain=int(held[ds[1]][3][0] > held[ds[0]][3][0]),
        )
        scores = {}
        for d, (p, _, games) in sub.items():
            pos, n, partner, _ = held[d]
            ys = branches[str(d)][1]
            row = []
            for b, (g, y) in enumerate(zip(games, ys, strict=True)):
                joined = b in partner
                common, paid = receipt(g, src, partner[b]) if joined else (0, 0)
                row.append(
                    [
                        int(g["won"]),
                        high(g, pulse),
                        y[2],
                        int(bool(partner)),
                        int(joined),
                        common,
                        paid,
                        int(b == p[3]),
                    ]
                )
            scores[d] = np.mean(row, axis=0)
        by[i].append([scores[d] for d in ds])
        for k, d in zip(("random", "guide"), ds, strict=True):
            pos, n, partner, _ = held[d]
            j = sub[d][0][3]
            counts.update([f"{k}_pos{pos}", f"{k}_act{sub[d][0][0]}"])
            counts[k + "_with_link"] += int(bool(partner))
            counts[k + "_linked_actions"] += len(partner)
            counts[k + "_actions"] += n
            counts[k + "_greedy_link"] += int(j in partner)
    if len(by) != 2:
        raise ValueError("incomplete opening")
    return np.mean([np.mean(s, axis=0) for s in by.values()], axis=0)


def main():
    validate()
    registry = graph()
    links = {k: set().union(*v) for k, v in registry["sources"].items()}
    receipts = json.loads((OUT / "returns.json").read_text())
    out = {
        "columns": [
            "wins",
            "high",
            "reward",
            "available",
            "linked",
            "co_play",
            "transfer",
            "unchanged",
        ]
    }
    for h in ROLES:
        p = Pulse(h)
        counts = Counter()
        arr = []
        for s in TRAIN:
            name = f"{h}-{s}"
            arr.append(
                analyze(
                    DATA / (name + ".gz"), p, receipts[name], registry, links, counts
                )
            )
            print(name, flush=True)
        rand, guide = np.swapaxes(arr, 0, 1)
        out[h] = {
            "counts": counts,
            "random": cluster(rand),
            "guide": cluster(guide),
            "delta": cluster(guide - rand),
        }
    write(Path("results/graph24-routes.json"), out)


if __name__ == "__main__":
    wait_for(OUT / "returns.json")
    main()
