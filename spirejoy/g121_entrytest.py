"""New policy streams from untouched Act 3 entries. Pair by opening, not by stream."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g112_bank import start_key
from g118_bank import score
from g121_entries import file, load
from g121_late import BASE, settings, stamp
from v8_collect import digest

ARMS = ("parent", "kl", "joint", "no_win", "finals")
STREAMS = range(121020000, 121020003)
OUT = Path("results/graph121-entrytest.json")
RAW = BASE / "entries-held.jsonl"


def source():
    return {
        "actors": {k: stamp(k) for k in ARMS},
        "input": digest(file("boss")),
        "code": digest(Path(__file__)),
    }


def jobs():
    return [(t, k, u) for t in load("boss") for k in ARMS for u in STREAMS]


def one(job):
    t, k, u = job
    cmd, env = settings(k, t["hero"], t["opening"], False)
    env.update(SPIRE_STREAM=str(u), SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(t["cut"]))
    x = json.loads(execute(cmd, env).stdout)
    i = t["first"]
    b = x["bosses"][str(i)]
    j = x["restart62"]
    if (
        j != len(t["cut"])
        or x["trace54"][:j] != t["cut"]
        or x["retry"]
        or x["practice"]
        or start_key(b) != t["key"]
        or b["act"] != 3
        or b["room"] != "boss"
    ):
        raise ValueError("invalid entry")
    joy = score(x, i, 3, j)[5]
    return [
        t["hero"],
        t["opening"],
        k,
        u,
        "cap" in x,
        {
            "first": int(b["cleared"]),
            "won": int(x["won"]),
            "J": joy,
            "highlight": int(x["won"] and joy >= 0.7),
        },
    ]


def report():
    lines = iter(RAW.read_text().splitlines())
    result = {"source": source(), "data": digest(RAW), "groups": {}}
    if result["source"] != json.loads(next(lines)):
        raise ValueError("changed setups")
    data = {}
    banned = set()
    for line, (t, k, u) in zip(lines, jobs(), strict=True):
        h, s, a, v, cap, m = json.loads(line)
        if (h, s, a, v) != (t["hero"], t["opening"], k, u):
            raise ValueError("entry mismatch")
        if cap:
            banned.add((h, s))
        data.setdefault((h, s), {}).setdefault(k, []).append(m)
    for h in HEROES:
        values = [z for p, z in data.items() if p[0] == h and p not in banned]
        stats = {
            "n": len(values),
            "caps": sum(p[0] == h for p in banned),
            "streams": len(STREAMS),
        }
        for metric in ("first", "won", "J", "highlight"):
            x = {k: [sum(t[metric] for t in z[k]) for z in values] for k in ARMS}
            stats[metric] = {
                "total": {k: sum(q) for k, q in x.items()},
                "distinct": {k: sum(s > 0 for s in q) for k, q in x.items()},
                "paired": {
                    a + "-" + b: paired(
                        [
                            (v - w) / len(STREAMS)
                            for v, w in zip(x[a], x[b], strict=True)
                        ]
                    )
                    for a, b in (
                        ("joint", "kl"),
                        ("finals", "joint"),
                        ("finals", "no_win"),
                        ("no_win", "joint"),
                    )
                },
            }
        result["groups"][h] = stats
    return result


if __name__ == "__main__":
    with (
        ThreadPoolExecutor(int(sys.argv[1])) as pool,
        RAW.with_suffix(".tmp").open("w") as f,
    ):
        print(encode(source()), file=f)
        for i, row in enumerate(pool.map(one, jobs()), 1):
            print(encode(row), file=f)
            if not i % 100:
                print(i, flush=True)
    RAW.with_suffix(".tmp").replace(RAW)
    OUT.write_text(encode(report()) + "\n")
