"""Evaluation only. Event order is necessary but does not attribute the draw to a discard."""

from collections import Counter, defaultdict

from v9_score import raw


def receipts(battle):
    x = raw(battle, 8, True)
    events = battle["events"]
    end = defaultdict(set)
    # Trace endpoints back along observed resource edges in the same turn.
    for i, node, _ in x["ledger"]:
        turn = events[i][1][0]
        pending = [node]
        while pending:
            j = pending.pop()
            if j in end[turn] or events[j][1][0] != turn:
                continue
            end[turn].add(j)
            pending.extend(x["parents"][j])
    manual = defaultdict(list)
    extra = defaultdict(dict)
    active = []
    later = set()
    enemy = set()
    received = defaultdict(set)
    paid = defaultdict(set)
    for i, (t, _, _, a) in events:
        if t > 8:
            break
        tag = a[0]
        if tag == "enemy":
            enemy.add(t)
        if tag == "play":
            active.append(i)
        if tag == "finish":
            active.pop()
        if not t or t in enemy:
            continue
        if tag == "discard" and active:
            manual[t].append(i)
        if tag == "draw":
            extra[t].pop(a[1], None)
            if t in manual and not a[3]:
                later.add(t)
                extra[t][a[1]] = i
        if tag == "burn":
            extra[t].pop(a[1], None)
        if tag == "play" and a[1] in extra[t]:
            extra[t].pop(a[1])
            if x["arrivals"][i] and x["arrivals"][i][:2] == (t, "extra"):
                received[t].add(i)
                if i in end[t]:
                    paid[t].add(i)
    if not set(paid) <= set(received) <= later <= set(manual):
        raise ValueError("broken timing")
    return Counter(
        fights=1,
        discard=len(manual),
        later=len(later),
        used=len(received),
        effective=len(paid),
        productive_fights=int(bool(paid)),
        productive_wins=int(bool(paid) and battle["cleared"]),
        repeated=int(len(paid) >= 2),
        multi=int(any(len(p) >= 2 for p in paid.values())),
    )


def audit(g):
    c = Counter()
    for b in g["bosses"].values():
        r = receipts(b)
        c.update(r)
        if b["room"] in ("elite", "boss"):
            c.update({b["room"] + "_" + k: v for k, v in r.items()})
    return c
