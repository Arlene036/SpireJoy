"""Generate training-only endgames by rewinding the self-play frontier."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g53_screen import execute
from g74_mix import BIN
from g76_play import configured
from g81_reach import OUT, read
from g85_play import BASE, TEST
from v8_collect import digest

SEARCH = BASE / "frontier.jsonl"
# Verified stage one actor, before any binary training.
WEIGHTS = Path("runs/g84/full/step64")
LIMIT = 160


def measure(g):
    fights = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    # Tie breaker only within the search for reachable training states.
    hits = sum(
        max(0, a[2] - max(0, a[3]))
        for _, (_, _, _, a) in fights[-1]["events"]
        if a[0] == "hit" and a[4]
    )
    return {
        "won": int(g["won"]),
        "acts": sum(b["cleared"] for b in fights if b["room"] == "boss"),
        "floor": g["floor"],
        "hits": hits,
        "actions": g["trace54"],
        "gates": g["gates54"],
    }


def attempt(h, s, i, path):
    cmd, env = configured(
        WEIGHTS, h, s, 90000000 + 200 * (s - 202110000) + i, "block", "unit"
    )
    t = (0.20, 0.35, 0.6, 1.0)[(i + i // 4) % 4]
    env.update(
        SPIRE_FAMILIES60=f"{t},1,1", SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(path)
    )
    g = json.loads(execute(cmd, env).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != len(path)
        or g["trace54"][: len(path)] != path
        or len(g["trace54"]) != g["end"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid prefix")
    return measure(g)


def key(r):
    return (r["won"], r["acts"], r["floor"], r.get("hits", -1))


def rewind(r, i, rng):
    actions = r["actions"]
    js = [j for j, a, _, _, _ in r["gates"] if a == 3]
    drafts = [
        j
        for j in range(js[0], len(actions))
        if actions[j][0] == 10 and actions[j][2] > 1
    ]
    start = js[-1]
    if i % 6 in (0, 1) and drafts:
        n = rng.choice(drafts[-(1 if i % 6 == 0 else 4) :])
    elif i % 6 == 2:
        n = start
    else:
        n = max(
            start, len(actions) - rng.randrange(3, max(5, len(actions) - start + 1))
        )
    return actions[:n]


def extend(row):
    s, h = row["opening"], row["hero"]
    rng = Random(s + 85)
    bank = [row["best"]]
    stats = []
    for i in range(LIMIT):
        parent = rng.choice(bank[:3])
        path = rewind(parent, i, rng)
        test = attempt(h, s, i, path)
        stats.append([len(path), *key(test)])
        if not any(b["actions"] == test["actions"] for b in bank):
            bank = sorted([test, *bank], key=key, reverse=True)[:4]
        if bank[0]["won"]:
            break
    return {"hero": h, "opening": s, "best": bank[0], "stats": stats}


def tasks():
    rows = read()
    jobs = []
    for h in HEROES:
        sub = [x for x in rows if h == x["hero"] and x["best"]["acts"] >= 2]
        jobs += sorted(sub, key=lambda x: key(x["best"]), reverse=True)[:7]
    if len(jobs) != 14 or {r["opening"] for r in jobs} & set(TEST):
        raise ValueError("invalid bank")
    return sorted(jobs, key=lambda x: x["hero"] == "Ironclad")


def build(n):
    header = {
        str(p): digest(p)
        for p in (
            Path(__file__),
            OUT,
            BIN,
            *(WEIGHTS / q for q in ("combat.e2ew", "build.e2ew", "edges.json")),
        )
    }
    jobs = tasks()
    part = SEARCH.with_suffix(".part")
    f = SEARCH if SEARCH.exists() else part
    done = []
    if f.exists():
        with f.open() as fp:
            if json.loads(next(fp)) != header:
                raise ValueError("search changed")
            done = list(map(json.loads, fp))
    if not SEARCH.exists():
        with ThreadPoolExecutor(n) as pool, part.open("a") as fp:
            if not fp.tell():
                print(encode(header), file=fp)
            for row in pool.map(extend, jobs[len(done) :]):
                print(encode(row), file=fp, flush=True)
                done.append(row)
                print(
                    row["hero"],
                    len(done),
                    key(row["best"]),
                    len(row["stats"]),
                    flush=True,
                )
        part.replace(SEARCH)
    for row, old in zip(done, jobs, strict=True):
        if row["opening"] != old["opening"] or key(row["best"]) < key(old["best"]):
            raise ValueError("invalid search")
    return done


if __name__ == "__main__":
    build(int(sys.argv[1]))
