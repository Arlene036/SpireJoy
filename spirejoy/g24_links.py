"""Post hoc only. Same-menu contrasts for a partner vs another pick and matched skip arms.

A matched later offer is a post-treatment filter. Paths can diverge before that
offer and a match does not guarantee identical upgrades or a common game state.
Never called from sampling, scoring, fitting, or checkpoint selection.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g21_collect import ROLES, TRAIN, write
from g22_signal import cluster
from g24_data import groups, validate
from g24_routes import Pulse, high
from g24_sample import DATA, OUT

FIELDS = ["win", "high", "reward"]


def evidence(menu, outcomes, src, partners, lookup):
    """Keep menu-level contrasts separate from interaction estimates."""
    vals = np.asarray(outcomes, dtype=float)
    names = [lookup(o) for o in menu[2]]
    if len(vals) != len(names):
        raise ValueError("outcome misalignment")
    positive = [i for i, n in enumerate(names) if n in partners]
    other = [i for i, n in enumerate(names) if n and n != src and n not in partners]
    skipped = [i for i, o in enumerate(menu[2]) if o[0] == 18]
    row = {}
    if positive:
        for k, subset in (("other", other), ("skip", skipped)):
            if subset:
                row[k] = vals[positive].mean(0) - vals[subset].mean(0)
    return row


def contrast(arms, links, lookup):
    """Adjacent vs non-adjacent cards in the observed graph. Missing mappings abstain."""
    out = defaultdict(list)
    for branches in arms.values():
        controls = {}
        for src, key, menu, held, outcomes in branches:
            if src == "__skip__":
                if key in controls:
                    raise ValueError("ambiguous replay")
                controls[key] = outcomes
        for src, key, menu, held, outcomes in branches:
            if not src or src not in held or src == "__skip__":
                continue
            neighbors = links.get(src, set()) - {src}
            rows = evidence(menu, outcomes, src, neighbors, lookup)
            for k, row in rows.items():
                out["linked_minus_" + k].append(row)
            if key not in controls or src in {lookup(o) for o in menu[2]}:
                continue
            base = np.asarray(controls[key], dtype=float)
            delta = np.asarray(outcomes, dtype=float) - base
            skip = [i for i, o in enumerate(menu[2]) if o[0] == 18]
            if len(skip) != 1:
                continue
            out["matched"].append(delta[skip[0]])
            for j, o in enumerate(menu[2]):
                n = lookup(o)
                if n:
                    group = "edge" if n in neighbors else "nonedge"
                    out[group].append(delta[j] - delta[skip[0]])
            if "other" in rows:
                d = evidence(menu, delta, src, neighbors, lookup)
                out["edge_minus_nonedge"].append(d["other"])
    return out


def record(path, ref, pulse, reg):
    def lookup(o):
        return reg["targets"].get(str(o[1])) if o[0] == 17 else None

    arms = defaultdict(list)
    for root, a, u, ds, sub in groups(path):
        i = root[-1]
        o = root[2][a]
        name = "__skip__" if o[0] == 18 else lookup(o)
        if not name:
            continue
        _, locations, saved = ref[str(i)][a]
        if ds != locations:
            raise ValueError("changed location")
        for d, (p, y, children) in sub.items():
            if name != "__skip__" and name not in y[1]:
                continue
            slot = next(j for j, item in enumerate(u["picks"]) if item[-1] == p[-1])
            key = (slot, *p[:2], tuple(map(tuple, p[2])))
            rows = saved[str(d)][1]
            outcomes = [
                [v[0], high(g, pulse), v[2]]
                for v, g in zip(rows, children, strict=True)
            ]
            arms[i].append((name, key, p, y[1], outcomes))
    return contrast(arms, reg["neighbors"], lookup)


def aggregate(rows):
    out = {}
    for k in (
        "linked_minus_other",
        "linked_minus_skip",
        "matched",
        "edge",
        "nonedge",
        "edge_minus_nonedge",
    ):
        collapsed = []
        for r in rows:
            block = r.get(k, [])
            collapsed.append([len(block), *np.sum(block, 0)] if block else [0, 0, 0, 0])
        stat = cluster(collapsed, ratios=True)
        stat.pop("agree", None)
        out[k] = stat
    return out


def main():
    validate()
    reg = graph()
    links = reg["neighbors"] = defaultdict(set)
    for k, members in reg["sources"].items():
        for n in set().union(*members):
            links[k].add(n)
            links[n].add(k)
    refs = json.loads((OUT / "returns.json").read_text())
    out = {"columns": FIELDS}
    for h in ROLES:
        pulse = Pulse(h)
        rows = []
        for s in TRAIN:
            tag = f"{h}-{s}"
            rows.append(record(DATA / (tag + ".gz"), refs[tag], pulse, reg))
            print(tag, flush=True)
        out[h] = aggregate(rows)
    write(Path("results/graph24-links.json"), out)


if __name__ == "__main__":
    main()
