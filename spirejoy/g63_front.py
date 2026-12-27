"""Explore continuations from unseen training openings and preserve upstream draft prefixes."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g62_expand import begin, bosses
from g62_front import roots, sample
from g62_mix import BIN
from g62_widen import roll
from g63_bank import BANK, read
from g63_pilot import BASE
from v8_collect import digest

THIRD = BASE / "third.jsonl"
FINAL = BASE / "final.jsonl"


def jobs(rows):
    for r in rows:
        if r["act"] == 3:
            cut = begin(r, 3)
            for u in range(7000, 7020):
                yield r["hero"], r["opening"], r["actions"][:cut], u


def collect(file, items, fn, n):
    head = {
        "code": {
            s: digest(Path(s))
            for s in ("g63_front.py", "g62_widen.py", "g62_front.py", "g62_expand.py")
        },
        "sim": digest(BIN),
        "bank": digest(BANK),
    }
    if file == FINAL:
        head["third"] = digest(THIRD)
    tmp = file.with_suffix(".part")
    existing = file if file.exists() else tmp
    rows = []
    if existing.exists():
        with existing.open() as f:
            if json.loads(next(f)) != head:
                raise ValueError("changed sources")
            rows = list(map(json.loads, f))

    def validate(x, t):
        h, s, seq, u = t
        if (x["hero"], x["opening"], x["stream"]) != (h, s, u) or (
            x["actions"] and x["actions"][: len(seq)] != seq
        ):
            raise ValueError("wrong prefix")

    for x, t in zip(rows, items[: len(rows)], strict=True):
        validate(x, t)
    if file.exists():
        if len(rows) != len(items):
            raise ValueError("missing attempts")
        return rows
    if not n:
        raise ValueError("missing exploration")
    work = items[len(rows) :]
    with ThreadPoolExecutor(n) as pool, tmp.open("a") as f:
        if not f.tell():
            print(encode(head), file=f)
        for x, t in zip(pool.map(fn, work), work, strict=True):
            validate(x, t)
            rows.append(x)
            print(encode(x), file=f)
            if len(rows) % 128 == 0:
                f.flush()
                print(file, len(rows), sum(y["won"] for y in rows), flush=True)
    tmp.replace(file)
    return rows


def data(n=0):
    start = read()
    extra = collect(THIRD, list(jobs(start)), roll, n)
    seqs = list(roots(start + extra))
    final = collect(
        FINAL, [(h, s, a, u) for h, s, a in seqs for u in range(8000, 8016)], sample, n
    )
    return start, extra, final


if __name__ == "__main__":
    for part in data(int(sys.argv[1])):
        for h in HEROES:
            a = [q for q in part if q["hero"] == h]
            print(
                h,
                len(a),
                sum(len(bosses(x)) == 2 for x in a if "gates" in x),
                sum(x["won"] for x in a),
                len({r["opening"] for r in a if r["won"]}),
            )
