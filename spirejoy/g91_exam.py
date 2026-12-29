"""Measure battle transfer on matched pre-boss states. Never optimize against this panel."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g76_schedule import HOLD
from g83_exam import start
from g90_exam import jobs
from g91_play import BASE, PAIRS, TEST, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

STANDARD = (
    "prior",
    "prior_net",
    "shared",
    "shared_net",
    "full",
    "full_net",
    "search",
    "binary",
    "prior_retain",
    "full_retain",
)
COLD = ("prior_cold", "shared_cold", "full_cold")
ACTORS = (*STANDARD, *COLD)
CONTRASTS = [
    *(p for p in PAIRS if set(p) <= set(STANDARD)),
    *((k, k.replace("_cold", "_net")) for k in COLD),
    ("full_cold", "prior_cold"),
    ("shared_cold", "prior_cold"),
]


def origin(k):
    return k.replace("_cold", "_net")


def play(task):
    k, (h, s, kind, path, _) = task
    cmd, env = settings(origin(k), h, s, False)
    env.update(SPIRE_PREFIX62=encode(path), SPIRE_TRAIL54="1")
    if k in COLD:
        env["SPIRE_FAMILIES60"] = "0.3,1,1"
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != len(path)
        or g["trace54"][: len(path)] != path
        or (origin(k).endswith("net") and g["probes51"])
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("bad prefix")
    j, menu = start(g, len(path))
    b = g["bosses"][str(j)]
    if b["act"] != (1 if kind == "entry" else 2) or b["room"] != "boss":
        raise ValueError("wrong boss")
    axes = credit(b, limit=window(b, True))[0]
    plays = Counter(t for _, (t, _, _, a) in b["events"] if a[0] == "play")
    return dict(
        hero=h,
        opening=s,
        act=b["act"],
        menu=sha256(encode(menu).encode()).hexdigest(),
        clear=int(b["cleared"]),
        proxy=scalar(axes),
        cap_any=int("cap" in g),
        turns=b["turns"],
        first_plays=plays[1],
        **axes,
    )


def read(k, n=0):
    rows = jobs()
    if k not in ACTORS or {r[1] for r in rows}.intersection(TEST):
        raise ValueError("unknown actor or overlap")
    stamp91 = {
        "actor": stamp(origin(k)),
        "key": k,
        "code": digest(Path(__file__)),
        "hold": digest(HOLD),
    }
    p = BASE / (k + ".exam")
    done = []
    if p.exists():
        with p.open() as f:
            if json.loads(next(f)) != stamp91:
                raise ValueError("new inputs")
            done = list(map(json.loads, f))
    if n and len(done) < len(rows):
        with p.open("a") as f, ThreadPoolExecutor(n) as pool:
            if not f.tell():
                print(encode(stamp91), file=f)
            for r in pool.map(play, [(k, t) for t in rows[len(done) :]]):
                print(encode(r), file=f, flush=True)
                done.append(r)
    if [(d["hero"], d["opening"]) for d in done] != [tuple(r[:2]) for r in rows]:
        raise ValueError("panel incomplete")
    if k in ("prior", "prior_net"):
        old = Path("runs/g90") / ("long" + k[5:] + ".exam")
        for d, line in zip(done, old.read_text().splitlines()[1:], strict=True):
            if any(d[t] != v for t, v in json.loads(line).items()):
                raise ValueError("old control changed")
    print(k, len(done), sum(r["clear"] for r in done), flush=True)
    return done


def aggregate(by):
    if any(
        len({r["menu"] for r in rows}) != 1 for rows in zip(*by.values(), strict=True)
    ):
        raise ValueError("mismatched menus")
    return {
        "outcomes": {
            k: {
                "n": len(rs),
                "wins": sum(r["clear"] for r in rs),
                "caps": sum(r["cap_any"] for r in rs),
                **{
                    t: fmean(r[t] for r in rs)
                    for t in (
                        "burst",
                        "chain",
                        "reuse",
                        "flow",
                        "proxy",
                        "first_plays",
                        "turns",
                    )
                },
            }
            for k, rs in by.items()
        },
        "diff": {
            a + "-" + b: {
                t: paired([x[t] - y[t] for x, y in zip(by[a], by[b], strict=True)])
                for t in ("clear", "proxy")
            }
            for a, b in CONTRASTS
        },
    }


def report():
    games = {k: read(k) for k in ACTORS}
    result = {
        "source": digest(Path(__file__)),
        "hold": digest(HOLD),
        "locks": {k: stamp(origin(k)) for k in ACTORS},
        "all": aggregate(games),
        "heroes": {
            h: {
                act: aggregate(
                    {
                        k: [r for r in rs if r["hero"] == h and r["act"] == act]
                        for k, rs in games.items()
                    }
                )
                for act in (1, 2)
            }
            for h in HEROES
        },
    }
    Path("results/graph91-exam.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    if int(sys.argv[1]):
        for actor in sys.argv[2:]:
            read(actor, int(sys.argv[1]))
    else:
        report()
