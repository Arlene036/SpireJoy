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

import g94_burst
import g94_cases as previous
from g26_eval import HEROES, encode
from g29_usage import name, vocab
from g88_chain import effects
from g95_eval import file, read
from g95_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def downstream(seq, plays, paid):
    """Join by energy provenance and card instance. Count at most once per fight."""
    events = dict(seq)
    sources = {
        p.i
        for p in plays.values()
        if p.auto
        and p.source in plays
        and p.seen("gain")
        and all(events[i][1] > e[1] for i, e in p.events["gain"])
    }
    result = set()
    for p in plays.values():
        if p.auto or not any(plays[i].turn == p.turn for i in p.funds & sources):
            continue
        for j, e in p.events["draw"]:
            if e[3]:
                continue
            for i, (turn, _, _, a) in seq:
                if i <= j:
                    continue
                if turn != p.turn or a[0] == "enemy":
                    break
                if (
                    a[0] not in ("draw", "burn", "discard", "gen", "play")
                    or a[1] != e[1]
                ):
                    continue
                if a[0] == "play" and i in plays and not plays[i].auto:
                    result.add("positive_draw_used")
                    if i in paid:
                        result.add("positive_draw_paid")
                break
    return result


def observe(game):
    stats = g94_burst.observe(game)
    for b in game["bosses"].values():
        limit = window(b, True)
        if limit > 120:
            continue
        signals = effects(b)
        if "positive_draw" in signals:
            paid = {p for _, p, n in raw(b, limit, True)["ledger"] if n > 0}
            signals.update(downstream(*timeline(b), paid))
        stats.update(signals)
    return stats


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
    Path(f"runs/g95/{k}-examples.json").write_text(encode(rows) + "\n")
    Path(f"results/graph95-{k}-receipts.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
