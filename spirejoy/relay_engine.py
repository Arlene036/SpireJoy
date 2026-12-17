"""Diagnostic of repeated supply in a final encounter, independent of card names.

Count a supplier only if another physical instance benefited along the same
turn's recorded resource path. A generated child can still do the damage.
Count at most two distinct turns per supplier. Do not train on this probe.
"""

from collections import Counter, defaultdict
from statistics import fmean

from reprise_reward import recurrence
from v9_score import raw


def supply(boss, *, detail=None):
    events = boss["events"]
    g = raw(boss, k=max(1, max(e[0] for _, e in events)), detail=True)
    uids = g["nodes"]
    created = set()
    stopped = set()
    upstream = {}
    hits = {}
    total = 0
    for i, (turn, _, _, ev) in events:
        tag = ev[0]
        if tag == "gen":
            created.add(ev[1])
        if tag == "enemy":
            stopped.add(turn)
        if tag == "hit":
            total += max(0, ev[2] - max(0, ev[3]))
            if turn and turn not in stopped:
                hits[i] = turn
        if tag != "play" or not turn or turn in stopped:
            continue
        # UID -> whether at least one direct transfer goes between two
        # distinct instances neither of which has a generation record.
        path = {}
        for p in g["parents"][i]:
            if p not in upstream or events[p][1][0] != turn:
                continue
            for uid, clean in upstream[p].items():
                path[uid] = path.get(uid, False) or clean
            if uids[p] != uids[i]:
                clean = uids[p] not in created and uids[i] not in created
                path[uids[p]] = path.get(uids[p], False) or clean
        upstream[i] = path
    if not total:
        raise ValueError("missing damage")
    all_links, embedded = defaultdict(Counter), defaultdict(Counter)
    assigned = supported = 0.0
    for i, node, mass in g["ledger"]:
        if (
            i not in hits
            or node not in upstream
            or hits[i] != events[node][1][0]
            or mass <= 0
        ):
            continue
        path = upstream[node]
        if not path:
            continue
        assigned += mass
        # Use the same denominator for both probes. Filtering a generator
        # cannot cause another card to inherit its share of an impact.
        part = mass / len(path)
        for uid, clean in path.items():
            all_links[uid][hits[i]] += part
            if clean:
                embedded[uid][hits[i]] += part
                supported += part
    broad, strict = [recurrence(table)[0] for table in (all_links, embedded)]
    if not (
        strict <= broad + 1e-6
        and strict <= supported + 1e-6
        and broad <= assigned + 1e-6
        and assigned <= total
    ):
        raise ValueError("overlapping attribution")
    if detail is not None:
        detail.update(
            {uid: dict(turns) for uid, turns in embedded.items() if len(turns) >= 2}
        )
    return {
        "repeated": min(1.0, broad / total),
        "embedded": min(1.0, strict / total),
        "supported": min(1.0, supported / total),
    }


def profile(g):
    if type(g["won"]) is not bool:
        raise ValueError("missing outcome")
    if not g["won"]:
        return None
    if len(g["bosses"]) != 2:
        raise ValueError("incomplete run")
    a, b = [supply(f) for f in g["bosses"].values()]
    return {k: fmean([a[k], b[k]]) for k in a}


def audit(profiles):
    wins = [r for r in profiles if r is not None]
    return {
        "wins": len(wins),
        "mean": {k: fmean(row[k] for row in wins) for k in wins[0]} if wins else {},
        "any": sum(row["repeated"] > 0 for row in wins),
        "retained": sum(row["embedded"] > 0 for row in wins),
    }
