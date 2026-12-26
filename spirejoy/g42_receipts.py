"""Post-training receipts only. Replay each selected run once and exclude these filters from PPO."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import STREAM, encode
from g30_eval import review
from g38_receipts import receipts
from g39_cards import PAIRS, first, follow
from g39_play import collect
from g42_eval import OUT, POLICIES, file, lock, read
from g42_report import save
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def payment(b):
    """Find the turn's discard-financed play and distinguish shield gained from shield used."""
    seq, plays = timeline(b)
    events = set()
    destinations = {}
    for i, node, n in raw(b, window(b, True), True)["ledger"]:
        if n > 0:
            destinations.setdefault(node, set()).add(seq[i][1][3][0])
    for p in plays.values():
        if p.auto:
            continue
        for src in p.funds:
            a = plays[src]
            if not (
                a.auto and a.source is not None and a.turn == p.turn and a.seen("gain")
            ):
                continue
            if p.seen("block"):
                events.add("paid_block")
            if "incoming" in destinations.get(p.i, ()):
                events.add("paid_guard")
            if "hit" in destinations.get(p.i, ()):
                events.add("paid_hit")
    return events


def audit(job):
    k, h, r = job
    _, g = collect(POLICIES[k], h, r["opening"], STREAM)
    if (
        g["picks"] != r["picks"]
        or ("cap" in g) != bool(r["cap"])
        or review(g) != r["review"]
    ):
        raise ValueError("unmatched playback")
    fights = [v for _, v in sorted(g["bosses"].items(), key=lambda t: int(t[0]))]
    events = set().union(*(receipts(b) for b in fights))
    for name, field in (
        ("triple", "triple"),
        ("trigger", "discard_auto"),
        ("settled", "discard_payoff"),
    ):
        if (name in events) != bool(r[field]):
            raise ValueError("event filter drifted")
    cards = {}
    if h == "Silent":
        if "used" in events:
            events.update(set().union(*(payment(b) for b in fights)))
        for c in PAIRS.keys() & r["usage"].keys():
            later = fights[first(g, c) :]
            cases = [follow(b, c) for b in later]
            tab = cards[c] = Counter(acquired=1, with_later=int(bool(later)))
            for key, n in sum(cases, Counter()).items():
                tab[key + "_events"] = n
                tab[key + "_runs"] = int(n > 0)
            tab["repeated_payoff"] = int(
                any(v["wave_poison"] >= 2 or v["auto_after_mark"] >= 2 for v in cases)
            )
    return events, cards


def select(h, r):
    return (
        r["triple"]
        if h == "Ironclad"
        else r["discard_auto"] or bool(PAIRS.keys() & r["usage"].keys())
    )


def inspect(k, pool):
    result = {}
    cards = {c: Counter() for c in PAIRS}
    for h, rows in read(k).items():
        if len(rows) != 1000:
            raise ValueError("incomplete sample")
        jobs = [(k, h, r) for r in rows if select(h, r)]
        c = Counter()
        for events, detail in pool.map(audit, jobs):
            c.update(events)
            for name, counts in detail.items():
                cards[name].update(counts)
        columns = (
            (
                "triple",
                "free_chain",
                "free_chain_win",
                "free_chain_hard_win",
                "free_chain_repeat",
            )
            if h == "Ironclad"
            else (
                "trigger",
                "refill",
                "used",
                "settled",
                "refill_zero",
                "settled_zero",
                "settled_win",
                "settled_hard_win",
                "settled_repeat",
                "paid_block",
                "paid_guard",
                "paid_hit",
            )
        )
        result[h] = {
            "n": len(rows),
            "replayed": len(jobs),
            **{col: c[col] for col in columns},
        }
    return result, cards


def main(keys, workers):
    events = {}
    cards = {}
    cache = {}
    with ThreadPoolExecutor(workers) as pool:
        for k in keys:
            meta = [
                lock(k),
                digest(file(k)),
                digest(Path(__file__)),
                digest(Path("g38_receipts.py")),
                digest(Path("g39_cards.py")),
            ]
            path = OUT / (k + "-receipts.json")
            if not path.exists():
                data = cache.get(encode(meta))
                if data is None:
                    data = inspect(k, pool)
                path.write_text(encode([meta, data]))
            stamp, tab = json.loads(path.read_text())
            if stamp != meta:
                raise ValueError("stale replays")
            cache[encode(stamp)] = tab
            events[k], cards[k] = tab
            print(k, events[k]["Silent"]["used"], flush=True)
    if set(keys) == set(POLICIES):
        save("-receipts", events)
        save("-cards", cards)


if __name__ == "__main__":
    main(sys.argv[2:] or list(POLICIES), int(sys.argv[1]))
