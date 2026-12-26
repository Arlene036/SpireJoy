"""Measure transfer on unseen parent decks. Always aggregate repeats within the opening."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode
from g35_challenge import interval
from g40_build import BIN
from g42_bank import OUT, bank
from g42_config import TRIALS
from g42_drill import drill
from g42_eval import POLICIES, lock, read
from g42_late import run
from g42_report import save
from v8_collect import digest

KEYS = ("parent42", "base42", "combat42", "joint42")
SALTS = range(501, 507)


def cases():
    fixed = bank(test=True)
    games = read("parent42")
    return [
        (h, kind, s)
        for h in HEROES
        for kind in ("boss", "late")
        for s in fixed[h][kind]
        + (
            [r["opening"] for r in games[h] if r["act1"] and not r["cap"]]
            if kind == "late"
            else []
        )
    ]


def measure(job):
    k, h, kind, s = job
    if kind == "boss":
        with TemporaryDirectory(dir=OUT) as tmp:
            r = drill((POLICIES[k], h, s, Path(tmp) / "sample.bin"), evaluation=True)
        return {
            "pass": r["wins"] / TRIALS,
            "damage": r["damage"],
            "any": r["any"],
            "J": r["joy"],
        }, r["parent"]
    rows = []
    first = None
    for salt in SALTS:
        rec, _, g = run((POLICIES[k], h, s, salt, None))
        signature = sha256(
            encode(
                [
                    [b for b in g["bosses"].values() if b["act"] == 1],
                    [p for p in g["picks"] if p[0] == 1],
                ]
            ).encode()
        ).hexdigest()
        if first is None:
            first = signature
        if first != signature or rec["cap"]:
            raise ValueError("mismatched suffix")
        rows.append(rec)
    return {
        name: mean(r[name] for r in rows)
        for name in ("acts", "cleared", "floor", "joy", "won")
    }, first


def merged(key, items, pool):
    stamp = {
        "actor": lock(key),
        "source": {
            str(k): digest(Path(k))
            for k in ("g42_challenge.py", "g42_late.py", "g42_drill.py", BIN)
        },
        "cases": items,
    }
    p = OUT / (key + "-challenge.json")
    if not p.exists():
        rows = list(pool.map(measure, [(key, *t) for t in items]))
        p.write_text(encode([stamp, rows]))
    before, rows = json.loads(p.read_text())
    if encode(before) != encode(stamp) or len(rows) != len(items):
        raise ValueError("stale tests")
    return rows


def summarize(items, cache):
    result = {}
    for k in KEYS:
        if [x[1] for x in cache[k]] != [x[1] for x in cache[KEYS[0]]]:
            raise ValueError("different parent")
    for h in HEROES:
        result[h] = {}
        for kind in ("boss", "late"):
            ix = [i for i, c in enumerate(items) if c[:2] == (h, kind)]
            info = result[h][kind] = {
                "openings": len(ix),
                "attempts": len(ix) * (TRIALS if kind == "boss" else len(SALTS)),
            }
            for k in KEYS:
                info[k] = {
                    col: mean(cache[k][i][0][col] for i in ix)
                    for col in cache[k][ix[0]][0]
                }
            for x, y in (
                (KEYS[1], KEYS[0]),
                (KEYS[2], KEYS[0]),
                (KEYS[3], KEYS[0]),
                (KEYS[3], KEYS[1]),
                (KEYS[3], KEYS[2]),
            ):
                info[x + "-" + y] = {
                    col: interval(
                        [cache[x][i][0][col] - cache[y][i][0][col] for i in ix]
                    )
                    for col in info[x]
                }
    return result


def main(n, keys):
    jobs = cases()
    if len(set(jobs)) != len(jobs):
        raise ValueError("duplicated starts")
    data = {}
    with ThreadPoolExecutor(n) as pool:
        for k in keys:
            data[k] = merged(k, jobs, pool)
            print(k, len(jobs), flush=True)
    if set(data) == set(KEYS):
        save("-challenge", summarize(jobs, data))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or KEYS)
