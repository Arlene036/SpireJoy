"""Build a common set of reachable A10 suffixes without filtering outcomes by reward."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g60_pilot import configure
from g61_stages import FOLDERS
from g62_bank import BANK, BASE, read
from g62_mix import BIN
from v8_collect import digest

EXTRA = BASE / "extra.jsonl"


def source():
    return {str(f): digest(f) for f in (BANK, BIN, Path(__file__), Path("g62_mix.py"))}


def bosses(row):
    return [j for j, a, _, _, room in row["gates"] if a == 3 and room == "boss"]


def begin(row, act):
    return next(g[0] for g in row["gates"] if g[1] == act)


def setup(folder, h, s, stream, mode, prefix):
    c, e = configure(folder, h, s, stream, mode)
    c[0] = BIN
    e["SPIRE_PREFIX62"] = encode(prefix)
    return c, e


def tasks(data):
    for row in data:
        if row["act"] < 3:
            continue
        for boundary, cut, n in [
            ("act", begin(row, 3), 6),
            ("boss", next(iter(bosses(row)), None), 8),
        ]:
            if cut is not None:
                for i in range(n):
                    yield (
                        row,
                        boundary,
                        cut,
                        i + 101 + (10 if boundary == "boss" else 0),
                    )


def sample(task):
    r, boundary, j, stream = task
    h, s = r["hero"], r["opening"]
    mode = "unit" if stream % 2 else "fight"
    c, e = setup(FOLDERS["strict"], h, s, stream, mode, r["actions"][:j])
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if (
        g["restart62"] != j
        or g["practice"]
        or g["retry"]
        or len(g["trace54"]) != g["end"]
        or g["trace54"][:j] != r["actions"][:j]
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("unexpected extension")
    return {
        "hero": h,
        "opening": s,
        "origin": boundary,
        "stream": stream,
        "gates": g["gates54"],
        "actions": g["trace54"],
        "won": int(g["won"]),
        "cap": int("cap" in g),
    }


def load(data):
    with EXTRA.open() as f:
        if json.loads(next(f)) != source():
            raise ValueError("bad sampler")
        rows = list(map(json.loads, f))
    for r, (p, k, j, u) in zip(rows, tasks(data), strict=True):
        if (r["hero"], r["opening"], r["origin"], r["stream"], r["actions"][:j]) != (
            p["hero"],
            p["opening"],
            k,
            u,
            p["actions"][:j],
        ):
            raise ValueError("bad extension")
    return rows


def main(n):
    data = read()
    src = source()
    tmp = EXTRA.with_suffix(".part")
    with tmp.open("x") as f, ThreadPoolExecutor(n) as pool:
        print(encode(src), file=f)
        b = w = 0
        for i, row in enumerate(pool.map(sample, tasks(data)), 1):
            print(encode(row), file=f)
            b += len(bosses(row)) == 2
            w += row["won"]
            if i % 64 == 0:
                print(i, b, w, flush=True)
    if src != source() or EXTRA.exists():
        raise ValueError("drift")
    tmp.replace(EXTRA)
    rows = load(data)
    for h in HEROES:
        subset = [r for r in rows if r["hero"] == h]
        print(
            h,
            len(subset),
            sum(len(bosses(x)) == 2 for x in subset),
            sum(x["won"] for x in subset),
        )


if __name__ == "__main__":
    main(int(sys.argv[1]))
