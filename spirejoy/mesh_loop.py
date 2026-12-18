"""End-of-run loop audit. Counts are diagnostics, not training payments."""

from collections import Counter
from statistics import mean

from joyrm.realized import timeline
from joyrm.rise import closing_index
from v9_score import raw


def productive(boss):
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in boss["events"])), detail=True)
    live = set()
    pending = [node for _, node, amount in graph["ledger"] if amount > 0]
    while pending:
        node = pending.pop()
        if node not in live:
            live.add(node)
            pending.extend(graph["parents"][node])
    return live


def conversion(events, plays, permanent, productive_plays):
    """Follow real draw cycles after a play exhausts a different original card.

    No threshold on deck size. Never pay for an exhaust or an unconverted draw.
    """
    burns = {
        j
        for p in plays.values()
        for j, a in p.events["burn"]
        if a[1] in permanent and a[1] != p.uid
    }
    if not burns:
        return {
            "start": None,
            "draws": 0,
            "extra": 0,
            "useful": 0,
            "paid": [],
            "signal": 0.0,
        }
    first = min(burns)
    played = {}
    pending = {}
    paid = []
    total = extra = useful = 0
    for i, (t, _, _, a) in events:
        if i <= first or a[0] not in ("play", "burn", "draw", "discard", "gen"):
            continue
        u, k = a[1:3]
        if u not in permanent:
            continue
        if a[0] == "draw":
            total += 1
            extra += int(not a[3])
            pending[u] = (i, k, not a[3])
        if a[0] in ("burn", "gen", "discard"):
            pending.pop(u, None)
        if a[0] != "play" or i not in plays:
            continue
        seen = pending.pop(u, None)
        p = plays[i]
        if seen and seen[1] == k and i in productive_plays:
            useful += 1
            prev = played.get(u)
            if (
                prev
                and prev.key == k
                and prev.end < seen[0]
                and prev.i in productive_plays
            ):
                paid.append(
                    {
                        "turn": t,
                        "card": k,
                        "uid": u,
                        "first": prev.i,
                        "draw": seen[0],
                        "play": i,
                        "extra": seen[2],
                    }
                )
        played[u] = p
    # Require actual returns by additional draw. The purity ratio is smoothed
    # by two unconverted draws.
    supported = [x for x in paid if x["extra"]]
    signal = min(1, len(supported) / 2) * useful / (total + 2)
    return {
        "start": first,
        "draws": total,
        "extra": extra,
        "useful": useful,
        "paid": paid,
        "signal": signal,
    }


def inspect(boss):
    """At rest count three zones. While resolving a card include the play zone."""
    events, plays = timeline(boss)
    buckets = boss["buckets"]
    start, n = boss["original"]
    original = range(start, start + n)
    if (
        len(buckets) != len(events)
        or n <= 0
        or any(len(b) != 5 or any(type(v) != int or v < 0 for v in b) for b in buckets)
    ):
        raise ValueError("invalid zone observation")
    end = closing_index(events)
    burns = [
        (i, t, a[1], a[2])
        for i, (t, _, _, a) in events[: end + 1]
        if t and a[0] == "burn"
    ]
    first = min((i for i, _, u, _ in burns if u in original), default=end + 1)
    moments = []
    last = 0
    for idx, t, z in boss["zones"]:
        cards = [u for zone in z for u in zone]
        if (
            len(z) != 5
            or len(cards) != len(set(cards))
            or not last <= idx <= end + 1
            or any(type(u) != int or u <= 0 for u in cards)
        ):
            raise ValueError("invalid decision boundary")
        last = idx
        if z[3] or not t:
            continue
        final_zones = z[:3]
        circulating = z[0] + z[1] + z[2]
        moments.append(
            {
                "at": idx,
                "turn": t,
                "pool": len(circulating),
                "parts": list(map(len, z)),
                "original": sum(u in original for u in circulating),
            }
        )
    if not moments:
        raise ValueError("no stable pre-action snapshot")
    last = moments[-1]
    # Last observed identities only. Do not recover unseen names using deck order.
    names = {
        a[1]: a[2]
        for _, (_, _, _, a) in events[: last["at"]]
        if a[0] in ("gen", "draw", "burn", "discard", "play")
    }
    last["cards"] = [
        [[u, names.get(u), u in original] for u in zone] for zone in final_zones
    ]
    tiny = next((m for m in moments if m["at"] > first and 0 < m["pool"] <= 8), None)
    origin = {u for _, _, u, _ in burns if u in original}
    counts = Counter(key for _, _, _, key in burns)
    outcomes = productive(boss)
    sizes = [sum(row[:4]) for row in buckets]
    previous = {}
    pending = {}
    hits = []
    opportunities = []
    begin = tiny["at"] if tiny is not None else end + 1
    for i, (t, _, _, a) in events[: end + 1]:
        if i < begin:
            continue
        if not 0 < sizes[i] <= 8:
            pending.clear()
            previous.clear()
            continue
        if a[0] not in ("draw", "play", "burn", "discard", "gen"):
            continue
        u, k = a[1:3]
        if u not in original:
            continue
        if a[0] == "gen":
            previous.pop(u, None)
            pending.pop(u, None)
        if a[0] == "draw":
            row = {
                "uid": u,
                "card": k,
                "turn": t,
                "index": i,
                "extra": not a[3],
                "result": "unresolved",
            }
            opportunities.append(row)
            pending[u] = row
        if a[0] in ("burn", "discard"):
            seen = pending.pop(u, None)
            if seen:
                seen["result"] = a[0]
        if a[0] != "play" or i not in plays:
            continue
        seen = pending.pop(u, None)
        if seen and seen["card"] == k:
            seen["result"] = "paid" if i in outcomes else "play"
            prev = previous.get(u)
            if (
                prev
                and prev.key == k
                and prev.end < seen["index"]
                and prev.i in outcomes
                and i in outcomes
            ):
                hits.append(
                    {
                        "uid": u,
                        "card": k,
                        "turn": t,
                        "first": prev.i,
                        "draw": seen["index"],
                        "play": i,
                        "extra": seen["extra"],
                    }
                )
        previous[u] = plays[i]
    return {
        "opening": n,
        "conversion": conversion(events, plays, original, outcomes),
        "last": last,
        "terminal": buckets[end],
        "closing": sum(buckets[end][:4]),
        "lowest": min(m["pool"] for m in moments),
        "at_eight": tiny,
        "turns": [
            m
            for i, m in enumerate(moments)
            if not i or m["turn"] != moments[i - 1]["turn"]
        ],
        "burn": len(burns),
        "unique": len({u for _, _, u, _ in burns}),
        "original_burn": len(origin),
        "outside_burn": sum(u not in original for _, _, u, _ in burns),
        "burn_cards": counts,
        "draws": opportunities,
        "returns": hits,
        "cycle": any(x["extra"] for x in hits),
        "sustained": len({h["turn"] for h in hits}) >= 2
        and any(x["extra"] for x in hits),
    }


def summarize(rows):
    if not rows:
        return {"battles": 0}
    small = [r for r in rows if r["at_eight"]]
    return {
        "battles": len(rows),
        "active_burn": sum(r["conversion"]["start"] is not None for r in rows),
        "productive_return": sum(bool(r["conversion"]["paid"]) for r in rows),
        "productive_extra": sum(r["conversion"]["signal"] > 0 for r in rows),
        "post_burn": {
            k: sum(r["conversion"][k] for r in rows)
            for k in ("draws", "extra", "useful", "signal")
        },
        "mean": {
            k: mean(r[k] for r in rows)
            for k in (
                "opening",
                "burn",
                "unique",
                "original_burn",
                "outside_burn",
                "closing",
                "lowest",
            )
        },
        "last_decision": mean(r["last"]["pool"] for r in rows),
        "last_zones": [mean(r["last"]["parts"][i] for r in rows) for i in range(5)],
        "last_original": mean(r["last"]["original"] for r in rows),
        "at_most_eight": len(small),
        "last_eight": sum(0 < r["last"]["pool"] <= 8 for r in rows),
        "end_eight": sum(0 < r["closing"] <= 8 for r in rows),
        "with_extra": sum(any(x["extra"] for x in r["draws"]) for r in small),
        "reused": sum(bool(r["returns"]) for r in small),
        "cycle": sum(r["cycle"] for r in rows),
        "sustained": sum(r["sustained"] for r in rows),
        "draw_outcome": Counter(x["result"] for r in small for x in r["draws"]),
        "underestimate": sum(
            r["last"]["pool"] > r["opening"] - r["original_burn"] for r in rows
        ),
    }
