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
from g95_cases import observe as prior_observe
from g98_eval import file, read
from g98_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def funding(plays, hit):
    """Count manual gain sources once. FIFO is an accounting convention."""
    stats = Counter()
    for p in plays.values():
        if p.auto or not p.seen("gain"):
            continue
        spent = [
            q
            for q in plays.values()
            if q.turn == p.turn and not q.auto and q.i > p.i and p.i in q.funds
        ]
        for prefix in (
            ("manual", "bloodletting")
            if p.key.upper().replace("_", "") in ("BLOODLETTING", "BLOODLETTINGCARD")
            else ("manual",)
        ):
            stats[prefix + "_gain"] += 1
            stats[prefix + "_funded"] += int(bool(spent))
            stats[prefix + "_multiple"] += int(len(spent) >= 2)
            stats[prefix + "_hit"] += int(any(q.i in hit for q in spent))
    return stats


def observe(game):
    out = prior_observe(game)
    for b in game["bosses"].values():
        limit = window(b, True)
        if limit > 120:
            continue
        seq, plays = timeline(b)
        hit = {
            j
            for i, j, n in raw(b, limit, True)["ledger"]
            if n > 0 and seq[i][1][3][0] == "hit"
        }
        stats = funding(plays, hit)
        out.update(stats)
        out.update({f"act{b['act']}_{k}": v for k, v in stats.items()})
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
    Path(f"runs/g98/{k}-examples.json").write_text(encode(rows) + "\n")
    Path(f"results/graph98-{k}-receipts.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
