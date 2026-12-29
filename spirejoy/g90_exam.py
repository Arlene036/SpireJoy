"""Secondary test: play an entire boss from identical pre-decision prefixes."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g76_schedule import HOLD, HOLD_COUNT
from g83_exam import score, start
from g87_schedule import curriculum
from g88_bank import INDEX
from g90_play import BASE, TEST, settings, stamp
from v8_collect import digest

ACTORS = (
    "prior",
    "prior_long",
    "prior_soft",
    "prior_both",
    "prior_net",
    "long",
    "long_net",
    "net",
    "full",
    "search",
    "old",
    "binary",
    "matched",
)
CONTRASTS = [
    ("prior_long", "prior"),
    ("prior_soft", "prior"),
    ("prior_both", "prior"),
    ("prior_both", "prior_long"),
    ("prior_both", "prior_soft"),
    ("long", "prior_long"),
    ("full", "prior_both"),
    ("full", "prior"),
    ("full", "long"),
    ("full", "search"),
    ("full", "net"),
    ("old", "prior"),
    ("net", "prior_net"),
    ("long_net", "prior_net"),
    ("net", "long_net"),
    ("full", "matched"),
    ("matched", "binary"),
]


def play(task):
    k, (h, s, kind, path, _) = task
    cmd, env = settings(k, h, s, False)
    env.update(SPIRE_PREFIX62=encode(path), SPIRE_TRAIL54="1")
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != len(path)
        or g["trace54"][: len(path)] != path
        or (k.endswith("net") and g["probes51"])
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid suffix")
    j, menu = start(g, len(path))
    b = g["bosses"][str(j)]
    if b["act"] != (1 if kind == "entry" else 2) or b["room"] != "boss":
        raise ValueError("wrong encounter")
    return {
        "hero": h,
        "opening": s,
        "act": b["act"],
        "menu": sha256(encode(menu).encode()).hexdigest(),
        "clear": int(b["cleared"]),
        "proxy": score(b),
        "cap_any": int("cap" in g),
    }


def jobs():
    rows = json.loads(HOLD.read_text())
    held = {s for _, s, *_ in rows}
    training = {x[1] for b in curriculum() for x in b}
    training.update(
        json.loads(t)["opening"] for t in INDEX.read_text().splitlines()[1:]
    )
    if (
        len(held) != len(rows)
        or held.intersection(training | set(TEST))
        or Counter((h, k) for h, _, k, *_ in rows)
        != {(h, k): HOLD_COUNT for h in HEROES for k in ("entry", "fight")}
    ):
        raise ValueError("panel not disjoint")
    return rows


def read(k, n):
    rows = jobs()
    source = {"actor": stamp(k), "code": digest(Path(__file__)), "hold": digest(HOLD)}
    p = BASE / (k + ".exam")
    done = []
    if p.exists():
        with p.open() as f:
            if json.loads(next(f)) != source:
                raise ValueError("changed input")
            done = list(map(json.loads, f))
    if n and len(done) < len(rows):
        with p.open("a") as f, ThreadPoolExecutor(n) as pool:
            if not f.tell():
                print(encode(source), file=f)
            for r in pool.map(play, [(k, t) for t in rows[len(done) :]]):
                print(encode(r), file=f, flush=True)
                done.append(r)
    if [(r["hero"], r["opening"]) for r in done] != [tuple(t[:2]) for t in rows]:
        raise ValueError("panel incomplete")
    print(k, len(done), sum(r["clear"] for r in done), flush=True)
    return done


def stats(by):
    if any(
        len({x["menu"] for x in seq}) != 1 for seq in zip(*by.values(), strict=True)
    ):
        raise ValueError("unmatched initial boss states")
    return {
        "counts": {
            k: {t: sum(x[t] for x in rows) for t in ("clear", "cap_any")}
            for k, rows in by.items()
        },
        "paired": {
            a + "-" + b: {
                t: paired([x[t] - y[t] for x, y in zip(by[a], by[b], strict=True)])
                for t in ("clear", "proxy")
            }
            for a, b in CONTRASTS
        },
    }


def report():
    data = {k: read(k, 0) for k in ACTORS}
    out = {
        "source": digest(Path(__file__)),
        "hold": digest(HOLD),
        "actors": {k: stamp(k) for k in ACTORS},
        "per_cell": HOLD_COUNT,
        "all": stats(data),
        "heroes": {
            h: {
                act: stats(
                    {
                        k: [x for x in rows if x["hero"] == h and x["act"] == act]
                        for k, rows in data.items()
                    }
                )
                for act in (1, 2)
            }
            for h in HEROES
        },
    }
    Path("results/graph90-exam.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if int(sys.argv[1]):
        for k in sys.argv[2:]:
            if k not in ACTORS:
                raise ValueError(k)
            read(k, int(sys.argv[1]))
    else:
        report()
