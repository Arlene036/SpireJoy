"""Replay natural decisions. Audit compression, payment, and whether terminal averages reward losing a fight."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g94_cases as cases
from g26_eval import encode
from g29_usage import name, vocab
from g108_receipts import audit_totals
from g109_receipts import observe
from g110_eval import file, read
from g110_play import settings, stamp
from v8_collect import digest


def one(job):
    with patch.multiple(cases, settings=settings, observe=observe):
        return cases.one(job)


def finalize(k, result):
    audit_totals(result["strikes"])
    Path(f"results/graph110-{k}-receipts.json").write_text(encode(result) + "\n")


def report(k, n):
    src = Path("results/graph15.json")
    names = json.loads(src.read_text())["community"]
    games = read(k)
    records = {h: {t: Counter() for t in names[h]} for h in games}
    strikes = {h: Counter() for h in games}
    shops = {h: Counter() for h in games}
    bosses, chain = Counter(), Counter()
    jobs = []
    for h, rows in games.items():
        idx = {
            i: name(t)
            for i, (kind, t) in vocab().items()
            if kind == "card" and name(t) in names[h]
        }
        jobs.extend((k, r, idx) for r in rows)
    with ProcessPoolExecutor(n) as pool:
        for j, (h, c, b, y, burst, store) in enumerate(pool.map(one, jobs), 1):
            if h != jobs[j - 1][1]["hero"]:
                raise ValueError("changed order")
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
            str(p): digest(Path(p))
            for p in (
                src,
                "g109_receipts.py",
                "g108_receipts.py",
                "g104_cases.py",
                "g103_cases.py",
                "g102_cases.py",
                "g101_cases.py",
                "g94_cases.py",
                "g91_receipts.py",
                "joyrm/settled30.py",
                "joyrm/realized.py",
                "v9_score.py",
            )
        },
        "bosses": bosses,
        "refunds": chain,
        "strikes": strikes,
        "shops": shops,
    }
    finalize(k, result)


if __name__ == "__main__":
    report(sys.argv[1], int(sys.argv[2]))
