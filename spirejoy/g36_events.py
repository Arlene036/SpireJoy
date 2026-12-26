"""Held-out receipts only. Time order and FIFO payment do not prove necessity."""

from collections import Counter

from joyrm.realized import timeline
from joyrm.settled30 import window
from v9_score import raw

EVENTS = (
    "discard_auto",
    "funded_payoff",
    "discard_payoff",
    "burn_hit_twice",
    "burn_hit_redrawn",
)


def receipt(b):
    seq, plays = timeline(b)
    first, n = b["original"]
    original = range(first, first + n)
    end = {p for _, p, amount in raw(b, window(b, True), True)["ledger"] if amount > 0}
    burned = set()
    first_hit = {}
    last_draw = {}
    flags = set()
    burns = {
        i: a[1]
        for p in plays.values()
        for i, a in p.events["burn"]
        if a[1] != p.uid and a[1] in original
    }
    for i, (_, _, _, ev) in seq:
        if i in burns:
            burned.add(burns[i])
        if ev[0] == "draw":
            last_draw[ev[1]] = i
        p = plays.get(i)
        if p is None:
            continue
        if p.auto:
            if p.source is not None:
                flags.add("discard_auto")
            continue
        if p.i in end:
            for src in p.funds:
                producer = plays[src]
                if producer.turn == p.turn and producer.seen("gain"):
                    flags.add("funded_payoff")
                    if producer.auto and producer.source is not None:
                        flags.add("discard_payoff")
        if burned and p.uid in original and p.uid not in burned and p.seen("hit"):
            if p.uid in first_hit and first_hit[p.uid] < i:
                flags.add("burn_hit_twice")
                if last_draw.get(p.uid, -1) > first_hit[p.uid]:
                    flags.add("burn_hit_redrawn")
            first_hit.setdefault(p.uid, p.end)
    return flags


def audit(g):
    c = Counter()
    for b in g["bosses"].values():
        c.update(receipt(b))
    return {k: int(c[k] > 0) for k in EVENTS}
