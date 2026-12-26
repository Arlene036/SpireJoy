"""Compare observed direct damage inside and beyond the eight-turn window."""

from collections import Counter

from v9_score import raw


def audit_fight(b):
    last = max(v[0] for _, v in b["events"])
    r = raw(b, max(8, last), True)
    per_turn = Counter()
    for index, _, n in r["ledger"]:
        t, _, _, e = b["events"][index][1]
        if e[0] == "hit":
            per_turn[max(1, t)] += n
    early = max((v for t, v in per_turn.items() if t <= 8), default=0)
    late = max((v for t, v in per_turn.items() if t > 8), default=0)
    return Counter(
        observed=1,
        past=int(last > 8),
        damage=sum(per_turn.values()),
        beyond=sum(v for t, v in per_turn.items() if t > 8),
        late_peak=int(late > early),
        matters=int(min(late, 60) > min(early, 60)),
        late_link=int(any(v for t, v in r["edges"].items() if t > 8)),
        late_won=int(late > early and b["cleared"]),
    )


def audit(g):
    counts = Counter()
    for b in g["bosses"].values():
        if b["room"] == "boss":
            counts.update(audit_fight(b))
    return dict(counts)
