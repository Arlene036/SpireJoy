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
from g98_cases import observe as original
from g101_eval import file, read
from g101_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def sequence(plays, hit):
    """Within a single battle. Co-occurrence and tracked spending stay separate."""
    out = Counter()
    for turn in {p.turn for p in plays.values()}:
        line = [p for p in plays.values() if p.turn == turn]
        manual = [p for p in line if not p.auto]
        sources = [
            p
            for p in line
            if p.auto
            and p.source in plays
            and plays[p.source].turn == turn
            and p.seen("gain")
        ]
        out["active_turns"] += 1
        if not sources:
            continue
        out["discard_refund_turns"] += 1
        first = min(p.i for p in sources)
        later = [p for p in manual if p.i > first]
        subsequent = [p for p in later if p.seen("gain") and p.drawn()]
        out["refund_then_3_plays"] += int(len(later) >= 3)
        relevant = {p.i for p in sources}
        payments = [
            i for i, p in enumerate(later, 1) if relevant & p.funds and p.i in hit
        ]
        if payments:
            out["refund_paid_hit"] += 1
            out["refund_late_first_hit"] += int(min(payments) >= 3)
        if subsequent:
            out["refund_then_draw_gain"] += 1
            out["refund_then_draw_gain_then_hit"] += int(
                any(p.i > subsequent[0].i and p.i in hit for p in later)
            )
    return out


def observe(game):
    out = original(game)
    for battle in game["bosses"].values():
        limit = window(battle, True)
        if limit > 120:
            continue
        seq, plays = timeline(battle)
        if any(p.auto and p.source in plays and p.seen("gain") for p in plays.values()):
            hit = {
                j
                for i, j, n in raw(battle, limit, True)["ledger"]
                if n > 0 and seq[i][1][3][0] == "hit"
            }
            out.update(sequence(plays, hit))
        else:
            out["active_turns"] += len({p.turn for p in plays.values()})
        for _, (_, _, _, event) in seq:
            if event[0] == "potion":
                out["potion_" + battle["room"]] += 1
        out["battles_" + battle["room"]] += 1
    return out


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
    Path(f"runs/g101/{k}-examples.json").write_text(encode(rows) + "\n")
    Path(f"results/graph101-{k}-receipts.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
