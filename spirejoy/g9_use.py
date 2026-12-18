"""Audit changed choices through to resource transfer and damage or absorbed block.

No result from this file is used during collection, training or terminal scoring.
Only observable transfers between original copies and direct outcomes are counted.
"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g5_evidence import key
from g6_run import graph
from g9_collect import OUT, ROLES, TEST, read, write
from g9_run import KEYS, validate
from joyrm.lineage import transfers
from v9_score import raw

DEST = Path("results/graph9-use.json")


def evidence(b):
    events = b["events"]
    lo, n = b["original"]
    names = {
        i: a[2] for i, (_, _, _, a) in events if a[0] == "play" and lo <= a[1] < lo + n
    }
    flow = raw(b, k=max(t for _, (t, *_) in events), detail=True)
    parents, _, _ = transfers(b, flow)
    paid = set()
    for j, i, amount in flow["ledger"]:
        if i not in names or amount <= 0:
            continue
        t, _, _, a = events[j][1]
        if a[0] == "incoming" or (
            a[0] == "hit" and a[5][0] == "self" and t == events[i][1][0]
        ):
            paid.add(i)
    relays = defaultdict(set)
    for i, edges in parents.items():
        if i not in names:
            continue
        for kind, p in edges:
            if kind != "play" or p not in names or names[p] == names[i]:
                continue
            relays[key(names[p], names[i])].add(i)
    return (
        set(names.values()),
        set(relays),
        {pair for pair, ii in relays.items() if ii & paid},
    )


def linked(held, selected, sources):
    if not selected:
        return set()
    return {
        key(selected, v)
        for v in set(held)
        if v != selected
        and (
            any(v in component for component in sources.get(selected, []))
            or any(selected in component for component in sources.get(v, []))
        )
    }


def opportunities(g, catalog):
    for pick, row in zip(g["picks"], g["kg"], strict=True):
        _, _, opts, c, _ = pick
        if len(opts) <= 1:
            continue
        _, held, _, raw_scores, _, _ = row
        old = int(np.argmax(raw_scores))
        kind, v = opts[c]
        name = catalog["targets"].get(str(v)) if kind == 17 else None
        yield old != c, kind == 17, name, linked(held, name, catalog["sources"])


def inspect(g, catalog):
    # Avoid duplicate attribution of the same relation within an episode.
    out = Counter(starts=1, wins=int(g["won"]))
    edges = {"all": set(), "changed": set()}
    for changed, take, name, pairs in opportunities(g, catalog):
        for group in ["all", "changed"] if changed else ["all"]:
            edges[group].update(pairs)
            out[group + "_menus"] += 1
            out[group + "_takes"] += take
            out[group + "_mapped"] += int(bool(name))
            out[group + "_linked"] += int(bool(pairs))
    if g["won"]:
        if len(g["bosses"]) != 2:
            raise ValueError("incomplete Boss ledger")
        bosses = [evidence(b) for b in g["bosses"].values()]
        deck = {c for c, _ in g["deck"]}
    for label, pairs in edges.items():
        out[label + "_with_link"] += int(bool(pairs))
        if not g["won"]:
            continue
        retained = {p for p in pairs if set(p) <= deck}
        both = {p for p in retained if any(set(p) <= names for names, _, _ in bosses)}
        passed = [both & sent for _, sent, _ in bosses]
        paid = [both & realized for _, _, realized in bosses]
        for k, m in (
            ("retained", retained),
            ("both", both),
            ("relay", set.union(*passed)),
            ("paid", set.union(*paid)),
            ("repeat", set.intersection(*paid)),
        ):
            out[label + "_" + k] += int(bool(m))
    return out


def main():
    stats = {}
    catalog = graph()
    for actor in KEYS:
        validate(actor)
        stats[actor] = {}
        for h in ROLES:
            c = Counter()
            for s in TEST:
                (g,) = read(OUT / actor / f"{h}-{s}.gz")
                c.update(inspect(g, catalog))
            stats[actor][h] = c
            print(
                actor,
                h,
                c["changed_menus"],
                c["changed_relay"],
                c["changed_paid"],
                flush=True,
            )
    write(DEST, stats)


if __name__ == "__main__":
    main()
