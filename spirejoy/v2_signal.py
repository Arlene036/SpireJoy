"""Diagnostics and provisional outcomes. No ID preferences or human score imputation."""

from collections import Counter
from itertools import groupby

import numpy as np

from effect_rules import load_vocab

V = load_vocab()


def clean(k):
    return k.removeprefix("CARD.").upper().replace("_", "").removesuffix("CARD")


def opt(p, a):
    return next(t[2] for t in p["tokens"] if t[0] == p["indices"][a])


def stats(d):
    # One exposure per name per observed turn, even when several copies appear.
    exposure = Counter()
    stranded = Counter()
    used = Counter()
    peak = 0.0
    pairs = Counter()
    battles = 0
    windows = 0
    throughput = []
    for _, fight in groupby(d["trace"], lambda x: x[0]):
        rows = list(fight)
        if rows[0][8] < 2 or rows[0][1] not in ("boss", "elite"):
            continue
        battles += 1
        links = set()
        best = 0.0
        for turn, block in groupby(rows, lambda x: x[2]):
            records = list(block)
            if turn > 6:
                continue
            played = [r[4] for r in records if r[6] == "play" and r[4]]
            # Require measurable progress, so playing indefinitely cannot improve the score.
            delta = max(0, records[0][3] - records[-1][3])
            if delta >= 20:
                links.update(
                    (k, l)
                    for j, k in enumerate(played)
                    for l in played[j + 1 : j + 4]
                    if l != k
                )
                best = max(best, min(1.0, len(played) / 11) * min(1.0, delta / 70))
                peak = max(peak, min(1.0, delta / 230))
            if records[-1][6] == "end_turn":
                shown = {k for r in records for k in r[9]}
                exposure.update(shown)
                used.update(set(played))
                stranded.update(set(records[-1][9]) - set(played))
                windows += 1
        pairs.update(links)
        throughput.append(best)
    coherence = sum(n >= 2 for n in pairs.values()) / max(1, len(pairs))
    dead = stranded.total() / max(1, exposure.total())
    pace = float(np.mean(throughput)) if throughput else 0.0
    q = (
        0.30 * min(1.0, coherence * 4)
        + 0.25 * pace
        + 0.25 * peak
        + 0.20 * (1 - dead if windows else 0.0)
    )
    win = int(d["outcome"] == "won")
    # Smooth development target only. Never threshold this into human joy.
    return {
        "win": win,
        "dead": dead,
        "repeat": coherence,
        "pace": pace,
        "peak": peak,
        "fights": battles,
        "proxy": q,
        "value": win * (0.16 + 0.84 * q**3),
        "size": len(d["deck"]),
    }


def future(d, p):
    # Prediction targets only. Mask an action not observed in hand in later battles.
    a = p["selected"]
    if p["kinds"][a] not in (17, 24, 31, 37):
        return None
    k = clean(V[opt(p, a)][1])
    seen = plays = left = 0
    for _, block in groupby(d["trace"][p["seen"] :], lambda r: (r[0], r[2])):
        rows = list(block)
        if not any(k == clean(x) for r in rows for x in r[9]):
            continue
        seen += 1
        act = any(r[6] == "play" and r[4] and clean(r[4]) == k for r in rows)
        plays += act
        left += (
            not act
            and rows[-1][6] == "end_turn"
            and any(k == clean(x) for x in rows[-1][9])
        )
    return (plays / seen, left / seen) if seen else None
