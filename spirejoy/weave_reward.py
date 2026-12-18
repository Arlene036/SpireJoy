"""Terminal payoff for an actively sustained supply chain. No scoring by card name."""

from collections import Counter, defaultdict
from math import sqrt

from relay_trace import bind, flatten, recurrent
from v9_score import raw


def refreshed(boss):
    """Match repeated settlements, then cap each new application at its own delta.

    The most recent verified play this turn can earn evidence. Uncredited old
    stacks and ambiguous plays are never carried forward to another turn.
    """
    events = boss["events"]
    last = {t: i for i, (t, _, _, e) in events if t and e[0] == "finish"}
    packets = bind(boss)
    rows = iter(packets)
    stack = []
    receipts = {}
    groups = defaultdict(list)
    for i, (t, _, _, e) in events:
        kind = e[0]
        if kind == "play":
            stack.append((i, flatten(e[-1]), Counter()))
        elif (
            kind == "power"
            and stack
            and e[2] > 0
            and not e[3]
            and e[4][1] in (None, "self")
        ):
            stack[-1][2][e[4][0], e[1]] += e[2]
        elif kind == "finish":
            node, before, gain = stack.pop()
            # Do not attribute either side of nested calls.
            if (
                stack
                or not t
                or t != events[node][1][0]
                or any(a[1][3][0] == "play" for a in events[node + 1 : i])
            ):
                continue
            after = flatten(e[-1])
            for key, n in after.items():
                delta = n - before.get(key, 0)
                if (
                    delta > 0
                    and delta == gain[key[:2]]
                    and sum(k[:2] == key[:2] for k in after) == 1
                ):
                    receipts[t, key] = [node, delta]
        elif (
            kind == "hit"
            and not stack
            and t in last
            and i > last[t]
            and e[5][0] is None
            and e[2] > max(0, e[3])
        ):
            turn, loss, amount, choices = next(rows)
            if turn != t or amount != e[5][1] or loss != e[2] - max(0, e[3]):
                raise ValueError("unaligned delayed event")
            exact = [row for row in choices if row[3] == amount]
            if len(exact) == 1 and exact[0][-1]:
                key = exact[0][:3]
                groups[key].append((i, t, amount, loss))
    if next(rows, None) is not None:
        raise ValueError("lost delayed event")
    bound = 0
    out = {}
    for key, items in groups.items():
        if not any(t != s and n != m for _, t, n, _ in items for _, s, m, _ in items):
            continue
        for i, t, _, loss in items:
            bound += loss
            entry = receipts.get((t, key))
            if entry and entry[1] > 0:
                spent = min(loss, entry[1])
                out[i] = (entry[0], spent)
                entry[1] -= spent
    if bound != recurrent(packets) or sum(x[1] for x in out.values()) > bound:
        raise ValueError("delayed budget mismatch")
    return bound, out


def measure(boss, extended):
    """Track damage on directed transfers between retained physical instances."""
    events = boss["events"]
    g = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    nodes = g["nodes"]
    made = set()
    stopped = set()
    paths = {}
    hits = {}
    total = 0
    for i, (t, _, _, e) in events:
        if e[0] == "enemy":
            stopped.add(t)
        if e[0] == "gen":
            made.add(e[1])
        if e[0] == "hit":
            total += max(0, e[2] - max(0, e[3]))
            if t and t not in stopped:
                hits[i] = t
        if e[0] != "play" or not t or t in stopped:
            continue
        edges = set()
        for p in g["parents"][i]:
            if p not in paths or events[p][1][0] != t:
                continue
            edges.update(paths[p])
            if nodes[p] != nodes[i] and nodes[p] not in made and nodes[i] not in made:
                edges.add((nodes[p], nodes[i]))
        paths[i] = edges
    if not total:
        raise ValueError("missing enemy loss")
    direct = {i: (node, n) for i, node, n in g["ledger"] if i in hits and n > 0}
    bound, late = refreshed(boss) if extended else (0, {})
    if set(direct).intersection(late):
        raise ValueError("overlapping damage")
    table = defaultdict(set)
    rows = []
    for i, (node, n) in (direct | late).items():
        turn = events[i][1][0]
        if node not in paths or events[node][1][0] != turn:
            continue
        edges = paths[node]
        if not edges:
            continue
        for a, b in edges:
            table[a, "supply"].add(turn)
            table[b, "use"].add(turn)
            table[a, b].add(turn)
        rows.append((n, edges, i in late))
    stats = Counter(damage=total, bound=bound, fresh=sum(n for _, n in late.values()))
    for amount, edges, delayed in rows:
        stats["linked"] += amount
        if delayed:
            stats["fresh_linked"] += amount
        if any(
            len(table[a, "supply"]) >= 2 or len(table[b, "use"]) >= 2 for a, b in edges
        ):
            stats["active"] += amount
            if delayed:
                stats["fresh_active"] += amount
        if any(len(table[edge]) >= 2 for edge in edges):
            stats["pair"] += amount
    if not (
        stats["pair"] <= stats["active"] <= stats["linked"] <= total
        and stats["fresh_active"]
        <= stats["fresh_linked"]
        <= stats["fresh"]
        <= bound
        <= total
    ):
        raise ValueError("invalid evidence nesting")
    return stats


def observe(game, extended):
    if type(game["won"]) is not bool:
        raise ValueError("missing terminal outcome")
    if not game["won"]:
        return 0.0, Counter()
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete final encounters")
    rows = [measure(b, extended) for b in game["bosses"].values()]
    a, b = sorted(sqrt(r["active"] / r["damage"]) for r in rows)
    return 0.35 * a + 0.65 * b, rows[0] + rows[1]


def terminal(original, activity):
    """One scalar after run termination, with no per-action bonus."""
    from loom_reward import payout

    w, r, q, v = original
    if not 0 <= activity <= w or r != payout(w, q, v):
        raise ValueError("invalid terminal record")
    return w * (0.04 + 0.96 * (0.5 * q**3 + 0.5 * max(v, activity)))
