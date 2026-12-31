"""Audit automatic discard refunds, subsequent draws, and downstream contributions."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g94_cases as previous
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g101_cases import observe as prior
from g102_eval import file, read
from g102_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_score import raw


def closing(b):
    """At settled pre-action boundaries, distinguish hand concentration from a redraw."""
    turns, plays = timeline(b)
    start, n = b["original"]
    original = set(range(start, start + n))
    removals = [
        (i, a[1])
        for p in plays.values()
        for i, a in p.events["burn"]
        if a[1] in original and a[1] != p.uid
    ]
    seen = set()
    last = None
    for i, t, z in b["zones"]:
        if z[3] or not z[4] or not any(j < i and uid in z[4] for j, uid in removals):
            continue
        # z[0:3] are the three live zones. A successful hit must follow the snapshot.
        live = sum(map(len, z[:3]))
        if live == 0:
            continue
        last = live
        if 2 * len(set(z[4]) & original) < n:
            continue
        seen.add("half")
        if live <= 8:
            seen.add("half_small")
        if live > 12:
            continue
        seen.add("half_compact")
        paid = {
            node
            for j, node, v in raw(b, window(b, True), True)["ledger"]
            if v > 0
            and j >= i
            and turns[j][1][3][0] == "hit"
            and node in plays
            and plays[node].i >= i
            and not plays[node].auto
        }
        if paid:
            seen.add("half_hit")
            if b["cleared"]:
                seen.add("half_hit_win")
        if max(Counter(plays[x].turn for x in paid).values(), default=0) >= 2:
            seen.add("half_multi")
            if b["cleared"]:
                seen.add("half_multi_win")
            break
    if removals and last is None:
        seen.add("missing")
    return seen


def observe(g):
    t = prior(g)
    for b in g["bosses"].values():
        if b["room"] != "boss":
            continue
        j = scalar(credit(b, limit=window(b, True))[0])
        t.update(
            boss_total=1,
            boss_j=j,
            boss_high=int(j >= 0.7),
            boss_high_won=int(b["cleared"] and j >= 0.7),
        )
        t.update("close_" + s for s in closing(b))
    return t


def one(job):
    with patch.multiple(previous, settings=settings, observe=observe):
        return previous.one(job)


def report(k, n):
    panel = Path("results/graph15.json")
    names = json.loads(panel.read_text())["community"]
    games = read(k)
    index = {
        h: {
            i: name(t)
            for i, (kind, t) in vocab().items()
            if kind == "card" and name(t) in names[h]
        }
        for h in HEROES
    }
    records = {h: {t: Counter() for t in names[h]} for h in HEROES}
    bosses, chain = Counter(), Counter()
    rows = []
    shops = {h: Counter() for h in HEROES}
    strikes = {h: Counter() for h in HEROES}
    data = [(k, r, index[h]) for h in HEROES for r in games[h]]
    with ProcessPoolExecutor(n) as pool:
        for j, (h, c, b, y, burst, store) in enumerate(pool.map(one, data)):
            r = data[j][1]
            if r["hero"] != h:
                raise ValueError("order")
            for t, val in c.items():
                records[h][t].update(val)
            bosses.update(b)
            chain.update(y)
            strikes[h].update(burst)
            shops[h].update(store)
            if (
                b.get("paid_8_redrawn")
                or y.get("empty_paid")
                or any(v.get("repeated") for v in c.values())
            ):
                rows.append(
                    {
                        "hero": h,
                        "seed": r["opening"],
                        "J": r["complete_j"],
                        "floor": r["floor"],
                        "won": r["won"],
                        "paid_8_redrawn": b.get("paid_8_redrawn", 0),
                        "refund_paid": y.get("empty_paid", 0),
                        "reused": [t for t, v in c.items() if v.get("repeated")],
                    }
                )
            if (j + 1) % 500 == 0:
                print(k, j + 1, flush=True)
    out = {
        "source": digest(Path(__file__)),
        "events": digest(Path("g101_cases.py")),
        "funding": digest(Path("g98_cases.py")),
        "observer": digest(Path("g95_cases.py")),
        "tracker": digest(Path("g91_receipts.py")),
        "actor": stamp(k),
        "data": digest(file(k)),
        "panel": digest(panel),
        "heroes": records,
        "bosses": bosses,
        "refunds": chain,
        "contrast": digest(Path("g94_burst.py")),
        "reader": digest(Path("g94_cases.py")),
        "effects": digest(Path("g88_chain.py")),
        "strikes": strikes,
        "shops": shops,
    }
    Path(f"runs/g102/{k}-examples.json").write_text(encode(rows) + "\n")
    Path(f"results/graph102-{k}-receipts.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
