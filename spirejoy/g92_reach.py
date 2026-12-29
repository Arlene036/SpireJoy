"""Training only. Mine late reset positions from existing scratch-only trajectories."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g53_screen import execute
from g81_bank import rank
from g81_reach import read
from g91_play import settings, stamp
from v8_collect import digest

ROOT = Path("runs/g92")
OUT = ROOT / "mine.jsonl"
ROOTS = 24
TRIALS = 112


def extend(row):
    h, s = row["hero"], row["opening"]
    rng = Random(s + 92000)
    beam = [row["best"]]
    history = []
    args, env = settings("shared", h, s, False)
    for i in range(TRIALS):
        if beam[0]["won"]:
            break
        parent = rng.choice(beam[:3])
        actions = parent["actions"]
        starts = [j for j, _, _, _, room in parent["gates"] if room]
        if i % 4 == 0:
            j = rng.randrange(starts[-1], len(actions))
        else:
            d = rng.choice((1, 1, 1, 2, 2, 3, 4, 5, 7))
            j = starts[-min(d, len(starts))]
            if i % 4 != 1:
                j = next(
                    (
                        t
                        for t in reversed(range(j))
                        if actions[t][0] in (9, 10, 15) and actions[t][2] > 1
                    ),
                    j,
                )
        prefix = actions[:j]
        env.update(
            SPIRE_PREFIX62=encode(prefix),
            SPIRE_TRAIL54="1",
            SPIRE_FAMILIES60=f"{(0.18, 0.45, 0.8)[i % 3]},1,1",
            SPIRE_STREAM=str(92000000 + 128 * (s - 202110000) + i),
        )
        g = json.loads(execute(args, env).stdout)
        if (
            g["practice"]
            or g["retry"]
            or g["restart62"] != j
            or g["trace54"][:j] != prefix
            or len(g["trace54"]) != g["end"]
            or ("cap" in g and g["cap"][0] != "turns")
        ):
            raise ValueError("invalid continuation")
        r = {
            "actions": g["trace54"],
            "gates": g["gates54"],
            "won": int(g["won"]),
            "floor": g["floor"],
            "acts": sum(
                b["room"] == "boss" and b["cleared"] for b in g["bosses"].values()
            ),
        }
        history.append([j, *rank(r)])
        if not any(x["actions"] == r["actions"] for x in beam):
            beam.append(r)
            rng.shuffle(beam)
            beam = sorted(beam, key=rank, reverse=True)[:6]
    return {
        "hero": h,
        "opening": s,
        "initial": rank(row["best"]),
        "best": beam[0],
        "history": history,
    }


def mine(n=0):
    paths = read()
    header = {
        "source": digest(Path(__file__)),
        "actor": stamp("shared"),
        "bank": digest(Path("runs/g81/late.jsonl")),
    }
    tmp = OUT.with_suffix(".part")
    f = OUT if OUT.exists() else tmp
    jobs = [
        a
        for pair in zip(
            *(
                sorted(
                    [x for x in paths if x["hero"] == h],
                    key=lambda x: rank(x["best"]),
                    reverse=True,
                )[:ROOTS]
                for h in HEROES
            ),
            strict=True,
        )
        for a in pair
    ]
    rows = []
    if f.exists():
        with f.open() as src:
            if json.loads(next(src)) != header:
                raise ValueError("changed bank")
            rows = list(map(json.loads, src))
    if not OUT.exists():
        if n <= 0:
            raise ValueError("incomplete mining")
        with ThreadPoolExecutor(n) as pool, tmp.open("a") as fp:
            if not fp.tell():
                print(encode(header), file=fp)
            for x in pool.map(extend, jobs[len(rows) :]):
                print(encode(x), file=fp, flush=True)
                print(
                    x["hero"],
                    x["opening"],
                    rank(x["best"]),
                    len(x["history"]),
                    flush=True,
                )
                rows.append(x)
        tmp.replace(OUT)
    for r, p in zip(rows, jobs, strict=True):
        if (r["hero"], r["opening"]) != (p["hero"], p["opening"]) or rank(
            r["best"]
        ) < rank(p["best"]):
            raise ValueError("incorrect origin")
    return rows


if __name__ == "__main__":
    mine(int(sys.argv[1]))
