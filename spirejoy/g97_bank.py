"""Paired map and camp continuations. Use a different opening per menu."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g71_credit import engine
from g86_bank import BANK, read
from g96_play import settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g97")
COUNT = {"train": {9: 768, 15: 384}, "panel": {9: 128, 15: 128}}
REPS = 3
FIELDS = ("won", "joy", "clear", "engine", "observed", "acts")


def plan():
    rng = Random(970301)
    pool = read()
    used = set()
    groups = {}
    for h in HEROES:
        entries = [r for r in pool if r["hero"] == h]
        rng.shuffle(entries)
        for part, quota in COUNT.items():
            for t in (15, 9):
                group = []
                for r in entries:
                    s = r["opening"]
                    if s in used:
                        continue
                    ids = [
                        i
                        for i, (k, _, n) in enumerate(r["actions"])
                        if k == t and n > 1
                    ]
                    if not ids:
                        continue
                    j = rng.choice(ids)
                    group.append((part, h, s, t, r["actions"][:j]))
                    used.add(s)
                    if len(group) == quota[t]:
                        break
                if len(group) != quota[t]:
                    raise ValueError("insufficient distinct openings")
                groups[part, h, t] = group
    jobs = []
    for part in COUNT:
        jobs.extend([r for h in HEROES for t in (9, 15) for r in groups[part, h, t]])
        rng.shuffle(jobs)
    return jobs


def config():
    return {
        "source": digest(Path(__file__)),
        "actor": stamp("practice"),
        "origin": digest(BANK),
        "rules": digest(Path("GRAPH97_PLAN.md")),
        "fields": list(FIELDS),
        "reps": REPS,
    }


def target(job):
    part, h, s, t, _ = job
    return BASE / part / f"{h}-{s}-{t}.npz"


def collect(job):
    _part, h, s, t, cut = job
    j = len(cut)
    c, e = settings("practice", h, s, False)
    e.update(
        SPIRE_FORK53=str(t),
        SPIRE_REPS53=str(REPS),
        SPIRE_PREFIX62=json.dumps(cut, separators=(",", ":")),
        SPIRE_TRAIL54="1",
        SPIRE_STREAM=str(97000000 + s),
    )
    with TemporaryDirectory(dir=BASE) as td:
        p = Path(td) / "roll.bin"
        c[5:7] = ["sweep", p, str(j)]
        g, *a = map(json.loads, execute(c, e).stdout.splitlines())
        (r,) = (u for u in decode(p) if u["index"] == j)
    n = r["n_classes"]
    if (
        g["restart62"] != j
        or g["trace54"][:j] != cut
        or r["dtype"] != t
        or n < 2
        or any(
            x["practice"]
            or x["retry"]
            or ("cap" in x and (x["cap"][0] != "turns" or x["won"]))
            for x in [g, *a]
        )
    ):
        raise ValueError(("invalid menu", s, j))
    act = a[0]["fork"][1]
    if [x["fork"] for x in a] != [
        [j, act, b, i, n] for b in range(REPS) for i in range(n)
    ] or any(g[k] != a[r["a"]][k] for k in ("bosses", "deck", "won", "floor", "picks")):
        raise ValueError(("missing matched arm", s))
    if any("cap" in x for x in a):
        return "cap"
    first = offset(g, j, False)
    pay = []
    for x in a:
        if any(g["bosses"][str(i)] != x["bosses"][str(i)] for i in range(first)):
            raise ValueError("prefix drift")
        v = evaluate(x, full=True)
        v.update(engine(x, first))
        v["clear"] = int(bool(v["won"]) or v["acts"] >= act)
        pay.append([v[k] for k in FIELDS])
    y = np.asarray(pay, dtype=float).reshape(REPS, n, len(FIELDS))
    if not np.isfinite(y).all():
        raise ValueError("bad returns")
    np.savez_compressed(target(job), **r, act=act, returns=y)
    return digest(target(job))


def bank(n=0, part=None):
    jobs = plan()
    source = config()
    for key in COUNT:
        (BASE / key).mkdir(parents=True, exist_ok=True)
    tmp = BASE / "menus.jsonl"
    prefix = []
    if tmp.exists():
        with tmp.open() as f:
            if json.loads(next(f)) != source:
                raise ValueError("different inputs")
            prefix = list(map(json.loads, f))
    if n and len(prefix) < len(jobs):
        with ProcessPoolExecutor(n) as pool, tmp.open("a") as out:
            if out.tell() == 0:
                print(encode(source), file=out, flush=True)
            for i, x in enumerate(pool.map(collect, jobs[len(prefix) :]), len(prefix)):
                line = [*jobs[i][:4], x]
                print(encode(line), file=out, flush=True)
                prefix.append(line)
                if len(prefix) % 64 == 0:
                    print(len(prefix), flush=True)
    data = []
    for job, line in zip(jobs, prefix, strict=True):
        if list(job[:4]) != line[:4]:
            raise ValueError("wrong menu")
        if line[4] == "cap" or (part is not None and job[0] != part):
            continue
        p = target(job)
        if digest(p) != line[4]:
            raise ValueError("stale row")
        if part:
            with np.load(p, allow_pickle=False) as f:
                r = {k: x.item() if x.ndim == 0 else x for k, x in f.items()}
            data.append(dict(r, hero=job[1], opening=job[2]))
    return data


if __name__ == "__main__":
    bank(int(sys.argv[1]))
