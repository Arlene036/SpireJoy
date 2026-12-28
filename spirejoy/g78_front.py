"""Build a terminal practice bank from earlier simulator runs only. No actor labels."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g62_expand import bosses
from g64_schedule import data, old, original
from g76_schedule import HOLD, PLAN
from g77_runtime import settings, stamp
from v8_collect import digest

BASE = Path("runs/g78")
FILE = BASE / "terminal.jsonl"


def candidates():
    train, extra, _ = data()
    forbidden = {x[1] for x in json.loads(HOLD.read_text())}
    forbidden.update(x[1] for b in json.loads(PLAN.read_text()) for x in b)
    unique = {}
    for r in original() + old()[0] + train + extra:
        h, s = r["hero"], r["opening"]
        if not r["actions"] or s in forbidden or len(bosses(r)) != 2:
            continue
        prefix = r["actions"][: bosses(r)[1]]
        unique[h, s, encode(prefix)] = (h, s, prefix)
    return list(unique.values())


def run(job):
    h, s, prefix, u = job
    cmd, env = settings("base", h, s, False)
    env.update(SPIRE_PREFIX62=encode(prefix), SPIRE_STREAM=str(u), SPIRE_TRAIL54="1")
    if u % 2:
        env["SPIRE_FAMILIES60"] = "0.3,1,1"
    g = json.loads(execute(cmd, env).stdout)
    n = len(prefix)
    if (
        g["restart62"] != n
        or g["trace54"][:n] != prefix
        or len(g["trace54"]) != g["end"]
        or g["retry"]
        or g["practice"]
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("bad suffix")
    return {
        "hero": h,
        "opening": s,
        "stream": u,
        "start": n,
        "gates": g["gates54"],
        "won": int(g["won"]),
        "actions": g["trace54"],
        "cap": int("cap" in g),
    }


def batch(items, path, workers, lock):
    tmp = path.with_suffix(".partial")
    f = path if path.exists() else tmp
    rows = []
    if f.exists():
        with f.open() as src:
            if json.loads(next(src)) != lock:
                raise ValueError("changed bank")
            rows = list(map(json.loads, src))
    if not path.exists():
        if workers < 1:
            raise ValueError("incomplete bank")
        with ThreadPoolExecutor(workers) as pool, tmp.open("a") as dest:
            if not dest.tell():
                print(encode(lock), file=dest)
            for row in pool.map(run, items[len(rows) :]):
                rows.append(row)
                print(encode(row), file=dest, flush=True)
                if len(rows) % 256 == 0:
                    print(len(rows), sum(r["won"] for r in rows), flush=True)
        tmp.replace(path)
    for r, (h, s, p, u) in zip(rows, items, strict=True):
        if (r["hero"], r["opening"], r["stream"], r["actions"][: r["start"]]) != (
            h,
            s,
            u,
            p,
        ):
            raise ValueError("bank mismatch")
    return rows


def history(workers=0):
    roots = candidates()
    tasks = [(*r, 7800000 + 8 * i + j) for j in range(8) for i, r in enumerate(roots)]
    lock = {
        "actor": stamp("base"),
        "code": digest(Path(__file__)),
        "inputs": digest(PLAN),
        "hold": digest(HOLD),
        "roots": len(roots),
    }
    BASE.mkdir(exist_ok=True)
    return batch(tasks, FILE, workers, lock)


if __name__ == "__main__":
    rows = history(int(sys.argv[1]))
    for h in HEROES:
        selected = [r for r in rows if r["hero"] == h]
        print(
            h,
            len(selected),
            len({x["opening"] for x in selected}),
            Counter(x["opening"] for x in selected if x["won"]),
        )
