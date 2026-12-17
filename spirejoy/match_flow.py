"""Video-motivated diagnostics for continuing a turn after reaching zero energy.

The indicators are observational. None feed back into policy updates.
"""

from collections import Counter

from v9_collect import read
from v9_score import raw


def observe(boss):
    events = boss["events"]
    graph = raw(boss, k=max(1, max(x[0] for _, x in events)), detail=True)
    # Link only within-turn actions. Spent block may resolve later.
    productive = {p for _, p, x in graph["ledger"] if x > 0}
    for p in sorted(graph["nodes"], reverse=True):
        if p in productive:
            productive.update(
                a for a in graph["parents"][p] if events[a][1][0] == events[p][1][0]
            )

    counts = Counter()
    prev = None
    for i, (t, en, _, e) in events:
        if t != prev:
            off = False
            empty = False
            refill = False
            pending = False
            previous_balance = None
            prev = t
        if e[0] == "enemy":
            off = True
        if off or not t:
            continue
        if e[0] == "spend" and e[1] > 0:
            if refill and previous_balance == en + e[1]:
                pending = True
                counts[t, "paid"] = 1
            refill = False
            if en == 0:
                empty = True
                counts[t, "zero"] = 1
        elif (
            e[0] == "gain"
            and e[1] > 0
            and en == e[1]
            and previous_balance == 0
            and empty
        ):
            refill = True
            counts[t, "gain"] = 1
        elif e[0] == "play" and not e[3]:
            if pending and i in productive:
                counts[t, "converted"] = 1
            pending = False
        elif e[0] == "draw" and not e[3] and empty:
            counts[t, "drew"] = 1
        if en != previous_balance and e[0] not in ("spend", "gain"):
            refill = False
        previous_balance = en
    result = Counter()
    for t, k in counts:
        result[k] += 1
        if k == "converted" and counts.get((t, "drew")):
            result["with_draw"] += 1
    return result


def flow(path, role, starts):
    wins = 0
    runs, turns = Counter(), Counter()
    for s in starts:
        (g,) = read(path / f"{role}-{s}.gz")
        if not g["won"]:
            continue
        wins += 1
        battles = list(map(observe, g["bosses"].values()))
        for b in battles:
            turns.update(b)
        for key in ("zero", "gain", "paid", "converted", "with_draw"):
            peak = max(b[key] for b in battles)
            runs[key] += int(peak > 0)
            runs[key + "_repeat"] += int(peak >= 2)
    return {"wins": wins, "runs": dict(runs), "turns": dict(turns)}
