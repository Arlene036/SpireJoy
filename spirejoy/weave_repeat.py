"""Opportunity control for exact repeated pairs. This test only uses immediate impacts."""

from collections import Counter, defaultdict
from itertools import combinations

from loom_probe import indexed_paths
from v9_collect import ROLES, read
from weave_trial import DEV, verify


def count_pairs(played, edges):
    """Mean intersection size under independent relabeling within each turn."""
    rows = Counter(matches=0, expected=0.0, opportunities=0)
    for t, links in edges.items():
        if any(a == b or a not in played[t] or b not in played[t] for a, b in links):
            raise ValueError("nonexistent resource transfer")
    for t, u in combinations(edges, 2):
        k = len(played[t] & played[u])
        if k < 2:
            continue
        p, q = len(played[t]), len(played[u])
        rows["matches"] += len(edges[t] & edges[u])
        rows["opportunities"] += 1
        rows["expected"] += (
            k * (k - 1) * len(edges[t]) * len(edges[u]) / (p * (p - 1) * q * (q - 1))
        )
    return rows


def check(boss):
    # The post-fit extractor ordinarily returns card types. Substitute
    # instance identifiers locally to distinguish copies of the same card.
    events = []
    played = defaultdict(set)
    made = set()
    stopped = set()
    for i, (t, en, block, e) in boss["events"]:
        if e[0] == "enemy":
            stopped.add(t)
        if e[0] == "gen":
            made.add(e[1])
        if e[0] == "play":
            if t and t not in stopped and e[1] not in made:
                played[t].add(e[1])
            e = [*e[:2], e[1], *e[3:]]
        events.append((i, (t, en, block, e)))
    packets, _ = indexed_paths({**boss, "events": events}, True)
    edges = defaultdict(set)
    for i, links, _ in packets:
        edges[events[i][1][0]].update(links)
    return count_pairs(played, edges)


def report(tag):
    folder, _ = verify(tag)
    result = {}
    for role in ROLES:
        stats = Counter()
        for s in DEV:
            (g,) = read(folder / f"{role}-{s}.gz")
            if g["won"]:
                row = Counter()
                for boss in g["bosses"].values():
                    row.update(check(boss))
                stats.update(row)
                stats.update(
                    wins=1,
                    observed=int(row["matches"] > 0),
                    possible=int(row["opportunities"] > 0),
                )
        result[role] = dict(stats)
    return result
