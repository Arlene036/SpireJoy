"""Post-run contrast of attributable effective damage with the logged striking number.

This deliberately does not modify JoyRM. No causal attribution from a power
change to a subsequent attack is inferred here.
"""

from collections import Counter

from joyrm.settled30 import credit, trace, window
from v9_score import raw


def tally(events, ledger, ticks):
    seen = set()
    effective, illustrated = Counter(), Counter()
    record = Counter()
    for i, _, n in [*ledger, *ticks]:
        turn, _, _, action = events[i][1]
        if action[0] != "hit" or n <= 0:
            continue
        if i in seen:
            raise ValueError("duplicate hit")
        seen.add(i)
        effective[turn] += n
        amount = n
        if action[4] and action[3] <= 0:
            if len(action) < 6 or not isinstance(action[5][1], int):
                record["unknown"] += 1
                continue
            strike = action[5][1]
            if not 0 <= strike <= 10000:
                record["unknown"] += 1
                continue
            amount = max(n, strike)
            record["lethals"] += 1
            record["excess_hits"] += int(strike > n)
            record["excess"] += amount - n
            record["large_finish"] += int(strike >= 60 > n)
        illustrated[turn] += amount
    a = min(60, max(effective.values(), default=0))
    b = min(60, max(illustrated.values(), default=0))
    record["fights"] = 1
    if not record["unknown"]:
        record.update(
            comparable=1,
            changed=int(b > a),
            newly_capped=int(b == 60 and a < 60),
            burst_delta=(b - a) / 60,
        )
    return record, a / 60


def observe(game):
    stats = Counter()
    for b in game["bosses"].values():
        limit = window(b, True)
        if limit > 120:
            stats["over_limit"] += 1
            continue
        path = raw(b, k=limit, detail=True)
        ledger = path["ledger"]
        ticks, links = trace(b, limit=limit)
        c, burst = tally(b["events"], ledger, ticks)
        if abs(credit(b, limit=limit)[0]["burst"] - burst) > 1e-8:
            raise ValueError("different base score")
        stats.update(c)
        stats.update(delay(b["events"], path, ticks, links))
    return stats


def delay(events, path, ticks, links):
    """First observed payoff per voluntarily played card. Count plays, never damage twice."""
    first = {}
    direct = set()
    parents = {i: set(v) for i, v in path["parents"].items()}
    for src, child, _ in links:
        parents[child].add(src)
    for i, node, n in path["ledger"] + list(ticks):
        if node is None or n <= 0:
            continue
        turn = events[i][1][0]
        first[node] = min(turn, first.get(node, turn))
        if events[node][1][0] == turn:
            direct.add(node)
    for node in sorted(parents, reverse=True):
        for p in parents[node]:
            if p >= node or p not in parents:
                raise ValueError("not a causal predecessor")
            if node in first:
                first[p] = min(first[node], first.get(p, first[node]))
    stats = Counter()
    for i in parents:
        turn, _, _, a = events[i][1]
        if a[0] != "play":
            raise ValueError("not a play")
        if a[3] or not turn:
            continue
        stats["manual"] += 1
        if i in direct:
            stats["direct_turn"] += 1
        elif i not in first:
            stats["unresolved"] += 1
        elif first[i] == turn:
            stats["same_turn_chain"] += 1
        elif first[i] > turn:
            stats["later_only"] += 1
            stats["later_2plus"] += int(first[i] - turn >= 2)
        else:
            raise ValueError("payoff predates action")
    return stats
