"""A diagnostic for delayed chains. Never part of the policy's training objective."""

from collections import defaultdict

from joyrm.settled30 import trace, window
from v9_score import raw


def chains(parents, flows, settlements, turns):
    """Trace each settlement upstream once, including non-damaging intermediates.

    An edge is witnessed if a reachable descendant actually spent a resource
    on damage or protection. Multiple links leading to one settlement give one
    endpoint, and many endpoints from one play give one productive trigger.
    """
    children = defaultdict(set)
    for node, srcs in parents.items():
        for src in srcs:
            if src >= node or src not in parents:
                raise ValueError("invalid order")
            children[src].add(node)
    roots = set()
    for src, node, _ in flows:
        if src >= node or src not in parents or node not in parents:
            raise ValueError("bad activation")
        roots.add(node)
        children[src].add(node)
    sinks = {node for i, node, n in settlements if node is not None and n > 0}
    if not sinks.issubset(parents):
        raise ValueError("unknown source")
    productive = sinks.copy()
    reached = roots.copy()
    for node in sorted(parents, reverse=True):
        if children[node] & productive:
            productive.add(node)
    for node in sorted(parents):
        if node in reached:
            reached.update(children[node])
    good = roots & productive
    paid_turns = {turns[i] for i, node, n in settlements if n > 0 and node in reached}
    count = len(paid_turns)
    return {
        "triggers": len(roots),
        "immediate": len(roots & sinks),
        "indirect_only": len(good - sinks),
        "converted": len(good),
        "output_plays": len(sinks & reached),
        "paid_turns": count,
        "recurrence": count / (count + 2),
    }


def observe(b):
    k = window(b, True)
    ticks, flows = trace(b, limit=k)
    g = raw(b, k, True)
    result = chains(
        g["parents"], flows, [*g["ledger"], *ticks], {i: e[0] for i, e in b["events"]}
    )
    return result
