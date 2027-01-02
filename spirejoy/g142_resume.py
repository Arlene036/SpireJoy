"""Post-hoc paired resumption at every observed non-capped Act 2 boss in the hold census."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g137_rescue as census
import g142_play as play
from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g131_open import read
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

STREAMS = range(142880000, 142880004)
KEYS = ("guard", "fixed", "joint", "choice", "soft")


def one(job):
    _, h, s, sha = job
    path = census.natural.path(job[:3])
    if s in play.TEST or digest(path) != sha:
        raise ValueError("invalid continuation")
    g = read(path)["game"]
    (b,) = [
        i
        for i in range(len(g["bosses"]))
        if g["bosses"][str(i)]["act"] == 2 and g["bosses"][str(i)]["room"] == "boss"
    ]
    j = next(p[0] for p in g["probes51"] if p[1] == b)
    prefix = g["trace54"][:j]
    out = {k: Counter() for k in KEYS}
    for stream in STREAMS:
        for key in KEYS:
            c, e = play.settings(key, h, s, False)
            e.update(
                SPIRE_STREAM=str(stream),
                SPIRE_SAMPLE122=str(stream * 1000000007 + s),
                SPIRE_TRAIL54="1",
                SPIRE_PREFIX62=encode(prefix),
            )
            r = json.loads(execute(c, e).stdout)
            if r["restart62"] != j or r["retry"] or r["practice"]:
                raise ValueError("wrong continuation")
            census.restore(g, r, b, j)
            x = r["bosses"][str(b)]
            if x["act"] != 2 or x["room"] != "boss":
                raise ValueError("wrong room")
            val = scalar(credit(x, limit=window(x, True))[0])
            out[key].update(
                n=1,
                cap=int("cap" in r),
                clear=int(x["cleared"]),
                score=val,
                high_clear=int(val >= 0.70 and x["cleared"]),
                reached_final=int(census.target(r) is not None),
                won=int(r["won"]),
            )
    return h, s, out


def group(rows):
    size = len(STREAMS)
    rate = {}
    for k in KEYS:
        total = Counter()
        for row in rows:
            if row[k]["n"] != size:
                raise ValueError("incomplete")
            total.update(row[k])
        rate[k] = {
            "totals": total,
            "any": sum(row[k]["clear"] > 0 for row in rows),
            "every": sum(row[k]["clear"] == size for row in rows),
        }
    diffs = {}
    for a, b in (
        ("joint", "fixed"),
        ("fixed", "guard"),
        ("joint", "guard"),
        ("choice", "joint"),
        ("soft", "joint"),
    ):
        diffs[a + "-" + b] = {
            field: paired([(r[a][field] - r[b][field]) / size for r in rows])
            for field in ("clear", "score", "high_clear", "reached_final", "won")
        }
    return {"openings": len(rows), "actors": rate, "paired": diffs}


def main(n):
    jobs = census.jobs("hold")
    with ProcessPoolExecutor(n) as pool:
        rows = list(pool.map(one, jobs))
    if len({(h, s) for h, s, _ in rows}) != len(jobs):
        raise ValueError("duplicate root")
    out = {
        "streams": list(STREAMS),
        "actors": {k: play.stamp(k) for k in KEYS},
        "heroes": {h: group([r for hero, _, r in rows if hero == h]) for h in HEROES},
        "source": {
            str(p): digest(Path(p))
            for p in (
                "g142_resume.py",
                "g142_play.py",
                "g137_rescue.py",
                "g137_open.py",
                census.natural.mark("hold"),
                "joyrm/settled30.py",
            )
        },
    }
    print(encode(out["heroes"]))
    Path("results/graph142-resume.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
