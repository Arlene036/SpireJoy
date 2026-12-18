"""Audit actual original-card reuse following compression. Evaluation only."""

from collections import Counter, defaultdict

from joyrm.realized import timeline


def cycle(boss):
    events, plays = timeline(boss)
    return observe(boss["original"], boss["zones"], events, plays)


def observe(original, zones, events, plays):
    start, n = original
    ids = range(start, start + n)
    out = Counter(fights=1, initial=n)
    burned = {
        u
        for p in plays.values()
        for _, (_, u, *_) in p.events["burn"]
        if u in ids and u != p.uid
    }
    active = sorted(
        j
        for p in plays.values()
        for j, a in p.events["burn"]
        if a[1] in ids and a[1] != p.uid
    )
    out["different_originals_exhausted"] = len(burned)
    out["all_exhaust_events"] = sum(e[0] == "burn" for _, (t, _, _, e) in events if t)
    points = [(idx, sum(map(len, z[:3]))) for idx, t, z in zones if t and not z[3]]
    if points:
        out["observed_end"] = 1
        out["last_pool"] = points[-1][1]
        out["last_eight"] = int(0 < points[-1][1] <= 8)
    else:
        out["unknown_end"] = 1
    compressed = next(
        (j for j, m in points if active and j > active[0] and 0 < m <= 8), None
    )
    out["compressed"] = int(compressed is not None)
    draws = defaultdict(list)
    for j, (_, _, _, e) in events:
        if e[0] == "draw":
            draws[e[1]].append(j)
    history = defaultdict(list)
    for j, p in plays.items():
        if p.uid not in ids or p.generated or p.auto or p.end <= j:
            continue
        hits = [
            a for _, a in p.events["hit"] if a[5][0] == "self" and a[2] > max(0, a[3])
        ]
        if not hits:
            continue
        key = (p.turn, p.uid, p.key)
        prior = history[key]
        if prior and prior[-1].end < j:
            out["manual_replay"] = 1
            draw = any(prior[-1].end < i < j for i in draws[p.uid])
            out["redraw" if draw else "no_draw_seen"] = 1
            if compressed is not None and j >= compressed:
                out["replay_after_compression"] = 1
            if len(prior) >= 2:
                out["three_manual_plays"] = 1
                if compressed is not None and j >= compressed:
                    out["third_after_compression"] = 1
        prior.append(p)
    return out
