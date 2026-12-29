"""Training-only reachability search. No future label or chosen action in an observation."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g53_screen import execute
from g74_mix import BIN
from g75_pilot import configured
from v8_collect import digest

BASE = Path("runs/g81")
WEIGHTS = Path("runs/g80/full/step64")
BUDGET = 48
N = 64
FIRST = 202110000
BANK = BASE / "reach.jsonl"


def sample(h, s, stream, prefix, t):
    cmd, env = configured(WEIGHTS, h, s, stream, "block", "unit")
    env.update(
        SPIRE_FAMILIES60=f"{t},1,1", SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(prefix)
    )
    g = json.loads(execute(cmd, env).stdout)
    a = g["trace54"]
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != len(prefix)
        or a[: len(prefix)] != prefix
        or len(a) != g["end"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid self-play path")
    f = g["gates54"]
    wins = [
        b["act"] for b in g["bosses"].values() if b["room"] == "boss" and b["cleared"]
    ]
    return {
        "actions": a,
        "gates": f,
        "won": int(g["won"]),
        "floor": g["floor"],
        "acts": len(wins),
        "cap": int("cap" in g),
        "stream": stream,
        "restart": len(prefix),
        "temp": t,
    }


def rank(r):
    return r["won"], r["acts"], r["floor"]


def cut(row, i, rng):
    if i % 7 == 0:
        return []
    candidates = [j for j, _, _, _, room in row["gates"] if room]
    if not candidates:
        return []
    back = rng.choice([1, 2, 2, 3, 4, 6])
    if back > len(candidates):
        return []
    j = candidates[-back]
    if i % 3 != 0:
        j = next(
            (
                k
                for k in reversed(range(j))
                if row["actions"][k][0] in (9, 10, 15) and row["actions"][k][2] > 1
            ),
            0,
        )
    return row["actions"][:j]


def run(job):
    h, s = job
    rng = Random(s)
    parents = []
    history = []
    for i in range(BUDGET):
        prefix = cut(rng.choice(parents[:3]), i, rng) if parents else []
        t = (0.3, 0.5, 1.0)[i % 3]
        r = sample(h, s, 81000000 + 100 * (s - FIRST) + i, prefix, t)
        history.append([r[k] for k in ("restart", "floor", "acts", "won", "cap")])
        if all(a["actions"] != r["actions"] for a in parents):
            parents.append(r)
            rng.shuffle(parents)
            parents = sorted(parents, key=rank, reverse=True)[:3]
        if r["won"]:
            break
    return {"hero": h, "opening": s, "best": parents[0], "history": history}


def build(n=0):
    source = {
        "code": digest(Path(__file__)),
        "bin": digest(BIN),
        "files": {
            key: digest(WEIGHTS / key)
            for key in ("build.e2ew", "combat.e2ew", "edges.json")
        },
    }
    jobs = [(h, FIRST + 2 * i + j) for i in range(N) for j, h in enumerate(HEROES)]
    rows = []
    tmp = BANK.with_suffix(".part")
    f = BANK if BANK.exists() else tmp
    if f.exists():
        with f.open() as fp:
            if json.loads(next(fp)) != source:
                raise ValueError("drift")
            rows = list(map(json.loads, fp))
        if [(r["hero"], r["opening"]) for r in rows] != jobs[: len(rows)]:
            raise ValueError("different starts")
    if not BANK.exists():
        with ThreadPoolExecutor(n) as pool, tmp.open("a") as out:
            if not out.tell():
                print(encode(source), file=out)
            for row in pool.map(run, jobs[len(rows) :]):
                rows.append(row)
                print(encode(row), file=out, flush=True)
                if len(rows) % 8 == 0:
                    print(
                        len(rows),
                        [
                            [
                                sum(
                                    x["best"]["acts"] >= i
                                    for x in rows
                                    if x["hero"] == h
                                )
                                for i in range(1, 5)
                            ]
                            for h in HEROES
                        ],
                        flush=True,
                    )
        tmp.replace(BANK)
    if len(rows) != len(jobs):
        raise ValueError("partial bank")
    return rows


if __name__ == "__main__":
    build(int(sys.argv[1]))
