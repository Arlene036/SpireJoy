"""Measure late-turn direct damage and distinguish multiple hits from replays."""

import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g103_cases as prior
from g26_eval import encode
from g104_eval import file, read
from g104_play import settings, stamp
from joyrm.realized import timeline
from joyrm.settled30 import window
from v8_collect import digest
from v9_score import raw


def closing(b):
    events, plays = timeline(b)
    t = max(ev[0] for _, ev in events)
    hits = [
        (node, amount)
        for idx, node, amount in raw(b, window(b, True), True)["ledger"]
        if events[idx][1][0] == t
        and events[idx][1][3][0] == "hit"
        and node in plays
        and plays[node].turn == t
    ]
    total = sum(amount for _, amount in hits)
    manual = [plays[n] for n in {n for n, _ in hits} if not plays[n].auto]
    repeated = len({p.key for p in manual}) < len(manual)
    reused = len({p.uid for p in manual}) < len(manual)
    return Counter(
        last_boss_turns=1,
        last_direct=total,
        last_60=int(total >= 60),
        last_100=int(total >= 100),
        last_multi_hit=int(len(hits) > len({n for n, _ in hits})),
        last_multi_play=int(len(manual) > 1),
        last_repeat=int(repeated),
        last_reuse=int(reused),
        last_repeat60=int(repeated and total >= 60),
        last_clear60=int(total >= 60 and b["cleared"]),
    )


def observe(g):
    out = prior.observe(g)
    for b in g["bosses"].values():
        if b["room"] == "boss":
            out.update(closing(b))
    return out


def one(job):
    with patch.multiple(prior.previous, settings=settings, observe=observe):
        return prior.previous.one(job)


def report(k, n):
    from concurrent.futures import ProcessPoolExecutor

    names = json.loads(Path("results/graph15.json").read_text())["community"]
    games = read(k)
    records = {h: {t: Counter() for t in names[h]} for h in games}
    strikes = {h: Counter() for h in games}
    shops = {h: Counter() for h in games}
    bosses, chain = Counter(), Counter()
    jobs = []
    for h, rows in games.items():
        index = {
            i: prior.name(t)
            for i, (kind, t) in prior.vocab().items()
            if kind == "card" and prior.name(t) in names[h]
        }
        jobs.extend((k, r, index) for r in rows)
    with ProcessPoolExecutor(n) as pool:
        for j, (h, c, b, y, burst, store) in enumerate(pool.map(one, jobs), 1):
            if h != jobs[j - 1][1]["hero"]:
                raise ValueError("order")
            for t, val in c.items():
                records[h][t].update(val)
            bosses.update(b)
            chain.update(y)
            strikes[h].update(burst)
            shops[h].update(store)
            if j % 500 == 0:
                print(k, j, flush=True)
    result = {
        "source": digest(Path(__file__)),
        "actor": stamp(k),
        "data": digest(file(k)),
        "heroes": records,
        "dependencies": {
            p: digest(Path(p))
            for p in (
                "g103_cases.py",
                "g102_cases.py",
                "g101_cases.py",
                "g94_cases.py",
                "g91_receipts.py",
                "joyrm/realized.py",
                "v9_score.py",
                "results/graph15.json",
            )
        },
        "bosses": bosses,
        "refunds": chain,
        "strikes": strikes,
        "shops": shops,
    }
    Path(f"results/graph104-{k}-receipts.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
