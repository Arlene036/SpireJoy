"""Name-level longitudinal diagnostics. These counters are unavailable to the actor."""

from collections import Counter
from functools import lru_cache
from itertools import combinations

from joyrm.lineage import transfers
from kg_run import inputs
from v9_score import raw


@lru_cache
def neighbors():
    return {k: set().union(*groups) for k, groups in inputs()["sources"].items()}


def key(a, b):
    return tuple(sorted((a, b)))


def selected(pick):
    kind, vid = pick[2][pick[3]]
    return inputs()["targets"].get(str(vid)) if kind == 17 else None


def opportunities(picks, history, links):
    early = set()
    stats = Counter()
    joined = set()
    for p, (_, deck, _, _) in zip(picks, history, strict=True):
        early.intersection_update(deck)
        a = selected(p)
        names = {inputs()["targets"].get(str(v)) for k, v in p[2] if k == 17}
        names.discard(None)
        related = {
            key(s, t)
            for s in early
            for t in names
            if s != t and (t in links.get(s, ()) or s in links.get(t, ()))
        }
        # Test actual selected pairs, even when both members were in the offer.
        picked = {key(s, a) for s in early if a and s != a and key(s, a) in related}
        if related:
            stats.update(opportunities=1, took=int(bool(picked)))
        if p[0] == 1 and a and a not in deck:
            early.add(a)
        joined.update(picked)
    return joined, stats


def played(b):
    # Track original combat copies. Reject generated lookalikes.
    lo, n = b["original"]
    original = range(lo, lo + n)
    names = {
        j: a[2]
        for j, (_, _, _, a) in b["events"]
        if a[0] == "play" and a[1] in original
    }
    pairs = {key(u, v) for u, v in combinations(set(names.values()), 2)}
    graph = raw(b, k=max(t for _, (t, *_) in b["events"]), detail=True)
    providers, _, _ = transfers(b, graph)
    witnessed = set()
    for i, parents in providers.items():
        if i not in names:
            continue
        for kind, p in parents:
            if kind == "play" and p in names and names[i] != names[p]:
                witnessed.add(key(names[i], names[p]))
    return pairs, witnessed


def trace(g):
    selected_pairs, stats = opportunities(g["picks"], g["kg"], neighbors())
    deck = {c for c, _ in g["deck"]}
    final = {p for p in selected_pairs if set(p) <= deck}
    stats.update(
        episodes=1, joined=len(selected_pairs), with_join=int(bool(selected_pairs))
    )
    if not g["won"]:
        return stats
    if len(g["bosses"]) != 2:
        raise ValueError("incomplete win record")
    first, second = [played(b) for b in g["bosses"].values()]
    together = final & (first[0] | second[0])
    receipt = final & (first[1] | second[1])
    if not receipt <= together:
        raise ValueError("pair attribution")
    stats.update(
        wins=1,
        retained=len(final),
        played=len(together),
        transfer=len(receipt),
        repeated=len(first[1] & second[1] & final),
        with_transfer=int(bool(receipt)),
        with_retained=int(bool(final)),
        with_played=int(bool(together)),
    )
    return stats
