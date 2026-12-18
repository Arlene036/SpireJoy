"""Post-fit observation of productive parallel copies, irrespective of identity."""

from collections import Counter, defaultdict

from v9_score import raw


def packets(boss):
    events = boss["events"]
    trace = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    stop = set()
    born = set()
    copies = defaultdict(set)
    hits = {}
    total = 0
    for i, (t, _, _, a) in events:
        if a[0] == "gen":
            born.add(a[1])
        elif a[0] == "enemy":
            stop.add(t)
        elif a[0] == "hit":
            total += max(0, a[2] - max(0, a[3]))
            if t and t not in stop:
                hits[i] = t
        elif a[0] == "play" and a[1] in born:
            copies[t, a[2]].add(a[1])
    groups = defaultdict(Counter)
    for i, node, damage in trace["ledger"]:
        if i not in hits:
            continue
        t, _, _, play = events[node][1]
        if t != hits[i]:
            raise ValueError("damage crossed a boundary")
        groups[t, play[2]][play[1]] += damage
    out = Counter(damage=total)
    for key, instances in groups.items():
        if len(instances) < 3:
            continue
        amount = sum(instances.values())
        out.update(groups=1, matched=amount)
        made = len(copies[key].intersection(instances))
        if made >= 1:
            out.update(generated=amount)
        if made >= 3:
            out.update(triple=amount)
    if not 0 <= out["triple"] <= out["generated"] <= out["matched"] <= total:
        raise ValueError("packet counted twice")
    return out


def echo(games, rows):
    result = Counter()
    for g, row in zip(games, rows, strict=True):
        if bool(row["win"]) != bool(g["won"]):
            raise ValueError("unaligned replay")
        if not g["won"]:
            continue
        totals = Counter()
        for boss in g["bosses"].values():
            totals.update(packets(boss))
        result.update(totals)
        result.update(wins=1)
        for key in ("matched", "generated", "triple"):
            result[key + "_wins"] += int(totals[key] > 0)
            result[key + "_high"] += int(totals[key] > 0 and row["high"])
            result[key + "_tenth"] += int(10 * totals[key] >= totals["damage"] > 0)
    return dict(result)
