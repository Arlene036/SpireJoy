"""Measure transfer at a boss and one combat earlier on identical held prefixes."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g76_schedule import HOLD, HOLD_COUNT
from g82_schedule import PLAN
from g83_play import BASE, KEYS, TEST, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

COMPARE = (
    ("full", "strict"),
    ("strict", "win"),
    ("full", "win"),
    ("strict", "prior"),
    ("full", "bare"),
)
ACTORS = ("prior", *KEYS)


def run(k, h, s, prefix):
    c, e = settings(k, h, s, False)
    e.update(SPIRE_PREFIX62=encode(prefix), SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != len(prefix)
        or g["trace54"][: len(prefix)] != prefix
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid reset")
    return g


def previous(g, cut):
    j = offset(g, len(cut), True)
    gates = g["gates54"]
    (i,) = [i for i, (_, _, _, t, _) in enumerate(gates) if t == j - 1]
    a, b = gates[i][0], gates[i + 1][0]
    return next(t for t in range(a, b) if cut[t][0] in (1, 2) and cut[t][2] > 1)


def start(g, n):
    j = offset(g, n, True)
    b = g["bosses"][str(j)]
    k, _, m = g["trace54"][n]
    if k not in (1, 2) or m < 2:
        raise ValueError("no real combat decision")
    return j, [b["boss"], b["act"], b["original"], k, m]


def score(b):
    return scalar(credit(b, limit=window(b, True))[0])


def play(job):
    key, (h, s, k, cut, _) = job
    act = 1 if k == "entry" else 2
    g = run(key, h, s, cut)
    at, menu = start(g, len(cut))
    b = g["bosses"][str(at)]
    pos = previous(g, cut)
    v = run(key, h, s, cut[:pos])
    first, before = start(v, pos)
    if first != at - 1 or b["act"] != act or b["room"] != "boss" or before[1] != act:
        raise ValueError("not adjacent")
    seq = [v["bosses"][str(i)] for i in range(first, len(v["bosses"]))]
    opponent = next(
        (i for i, x in enumerate(seq) if x["room"] == "boss" and x["act"] == act), None
    )
    return {
        "hero": h,
        "opening": s,
        "act": act,
        "position": pos,
        "start": [menu, before],
        "direct": int(b["cleared"]),
        "direct_j": score(b),
        "first": int(seq[0]["cleared"]),
        "second": int(len(seq) >= 2),
        "both": int(len(seq) >= 2 and seq[1]["cleared"]),
        "arrive": int(opponent is not None),
        "target": int(opponent is not None and seq[opponent]["cleared"]),
        "different": int(opponent is not None and opponent != 1),
        "first_j": score(seq[0]),
        "two_j": sum(score(x) for x in seq[:2]) / 2,
        "caps": int("cap" in g) + int("cap" in v),
    }


def collect(k, workers, rows):
    p = BASE / (k + ".exam")
    header = {"actor": stamp(k), "held": digest(HOLD), "code": digest(Path(__file__))}
    done = []
    if p.exists():
        with p.open() as f:
            if json.loads(next(f)) != header:
                raise ValueError("exam changed")
            done = list(map(json.loads, f))
    if len(done) < len(rows):
        with p.open("a") as f, ThreadPoolExecutor(workers) as pool:
            if not f.tell():
                print(encode(header), file=f)
            for r in pool.map(play, [(k, x) for x in rows[len(done) :]]):
                print(encode(r), file=f, flush=True)
                done.append(r)
    if [(x["hero"], x["opening"]) for x in done] != [tuple(x[:2]) for x in rows]:
        raise ValueError("incomplete panel")
    print(
        k,
        len(done),
        *[sum(r[t] for r in done) for t in ("direct", "first", "both", "target")],
        flush=True,
    )
    return done


def stats(rows):
    count = len(rows["strict"])
    if not count or any(
        len(
            {
                encode([x[t] for t in ("hero", "opening", "act", "position", "start")])
                for x in group
            }
        )
        != 1
        for group in zip(*rows.values(), strict=True)
    ):
        raise ValueError("unpaired tests")
    names = (
        "direct",
        "first",
        "second",
        "both",
        "arrive",
        "target",
        "different",
        "caps",
        "direct_j",
        "first_j",
        "two_j",
    )
    values = {
        k: np.array([[r[t] for t in names] for r in data]) for k, data in rows.items()
    }
    return {
        "n": count,
        "totals": {
            k: dict(zip(names, v.sum(0).tolist(), strict=True))
            for k, v in values.items()
        },
        "deltas": {
            a + "-" + b: {
                t: paired(d)
                for t, d in zip(names, (values[a] - values[b]).T, strict=True)
            }
            for a, b in COMPARE
        },
    }


def main(workers, only):
    rows = json.loads(HOLD.read_text())
    deny = set(TEST) | {r[1] for b in json.loads(PLAN.read_text()) for r in b}
    if (
        len({x[1] for x in rows}) != len(rows)
        or deny.intersection(x[1] for x in rows)
        or Counter((x[0], x[2]) for x in rows)
        != {(h, k): HOLD_COUNT for h in HEROES for k in ("entry", "fight")}
    ):
        raise ValueError("overlap")
    data = {k: collect(k, workers, rows) for k in only or ACTORS}
    if only:
        return
    doc = {
        "code": digest(Path(__file__)),
        "exam": digest(HOLD),
        "plan": digest(PLAN),
        "actors": {k: stamp(k) for k in data},
        "logs": {k: digest(BASE / (k + ".exam")) for k in data},
        "combined": stats(data),
        "heroes": {
            h: {
                str(a): stats(
                    {
                        k: [r for r in t if r["hero"] == h and r["act"] == a]
                        for k, t in data.items()
                    }
                )
                for a in (1, 2)
            }
            for h in HEROES
        },
    }
    Path("results/graph83-exam.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
