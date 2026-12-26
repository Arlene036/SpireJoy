"""Post hoc game-level counts, independent of score and training selection."""

from collections import Counter

from g43_evidence import proof
from joyrm.realized import timeline
from joyrm.settled30 import window
from v9_score import raw


def payments(b):
    seq, plays = timeline(b)
    ends = {j for _, j, x in raw(b, window(b, True), True)["ledger"] if x > 0}
    flags = set()
    for p in plays.values():
        if p.auto or not p.drawn():
            continue
        for j in p.funds:
            a = plays[j]
            if not (
                a.auto and a.source is not None and a.turn == p.turn and a.seen("gain")
            ):
                continue
            flags.add("paid_draw")
            if any(seq[i][1][1] == e[1] for i, e in a.events["gain"]):
                flags.add("paid_draw_zero")
            ids = {e[1] for i, e in p.events["draw"] if not e[3]}
            for q in plays.values():
                if q.turn == p.turn and q.i > p.i and q.uid in ids and q.i in ends:
                    flags.add("paid_draw_outcome")
    return flags


def audit(g, h, v, decisions):
    flags, cards = proof(g, h, v)
    extra = set()
    if "used" in flags:
        for b in g["bosses"].values():
            extra.update(payments(b))
    choices = Counter()
    counts = Counter((f, n) for f, n, *_ in decisions)
    for f, n, hand, z, c, m, tag in decisions:
        ev = g["bosses"][str(f)]["events"]
        if (
            counts[f, n] != 1
            or len(m) < 2
            or len(m) != len(hand)
            or any(len(x) != 1 for x in m)
        ):
            continue
        if n >= len(ev) or ev[n][1][3][0] != "discard" or not any(tag) or all(tag):
            continue
        following = ev[n + 1][1][3] if n + 1 < len(ev) else []
        if following and following[0] == "discard":
            continue
        uid = ev[n][1][3][1]
        choices.update(
            menus=1,
            selected=int(bool(tag[c])),
            auto=int(
                len(following) >= 4 and following[:2] == ["play", uid] and following[3]
            ),
        )
    return sorted(set(flags) | extra), cards, dict(choices)
