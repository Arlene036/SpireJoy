"""Inspect whether graph-altered picks were retained, played and linked to a transfer."""

from collections import Counter
from functools import lru_cache

import numpy as np

from g5_evidence import key, played, selected
from g6_run import graph


@lru_cache
def neighbors():
    links = {}
    for name, groups in graph()["sources"].items():
        for g in groups:
            for other in g:
                if other != name:
                    links.setdefault(name, set()).add(other)
                    links.setdefault(other, set()).add(name)
    return links


def changed(g):
    """First acquisitions where the same tower locally ranks another card without KG."""
    events = Counter()
    touched = set()
    for p, (i, held, _, raw) in zip(g["picks"], g["kg"], strict=True):
        if i != p[-1]:
            raise ValueError("misaligned history")
        if p[3] == np.argmax(raw):
            continue
        events.update(swaps=1)
        name = selected(p)
        if not name or name in held:
            continue
        pairs = {key(name, x) for x in neighbors().get(name, set()).intersection(held)}
        events.update(novel=1, linked=int(bool(pairs)))
        touched.update(pairs)
    return events, touched


def outcome(g):
    events, pairs = changed(g)
    events.update(
        runs=1, affected=int(bool(events["swaps"])), with_pair=int(bool(pairs))
    )
    if not g["won"] or not pairs:
        return events, Counter()
    final = {c for c, _ in g["deck"]}
    kept = {p for p in pairs if set(p) <= final}
    (a, u), (b, v) = [played(boss) for boss in g["bosses"].values()]
    used = kept & (a | b)
    evidence = kept & (u | v)
    if not evidence <= used:
        raise ValueError("broken chain")
    events.update(
        wins_with_pair=1,
        kept=int(bool(kept)),
        used=int(bool(used)),
        witness=int(bool(evidence)),
        repeated=int(bool(evidence & u & v)),
    )
    return events, Counter([" + ".join(p) for p in sorted(evidence)])
