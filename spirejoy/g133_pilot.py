"""Uniformly sample one secondary choice per natural development start.

Use the existing simulator, verify the on-policy trajectory exactly before
using four new continuations of every legal action. Exclude all test starts.
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

import g133_play as play
from g26_eval import HEROES, encode
from g53_screen import execute
from g56_policy import offset
from g128_data import freeze
from g131_open import guard, read, save
from joyrm.post127 import evaluate
from v8_collect import digest
from v9_data import decode

ROOT = play.BASE / "secondary"
SPLIT = {"train": range(319300000, 319300128), "dev": range(319400000, 319400064)}
REPS = 4
INDEX = ROOT / "index.json"


def origin():
    starts = [i for group in SPLIT.values() for i in group]
    if len(set(starts)) != len(starts) or min(starts) <= max(play.HOLD):
        raise ValueError("overlap")
    return {
        "actor": play.stamp("guard"),
        "files": {
            k: digest(Path(k))
            for k in (
                "g133_pilot.py",
                "g131_open.py",
                "g128_data.py",
                "g56_policy.py",
                "joyrm/post127.py",
                "joyrm/settled30.py",
                "v9_data.py",
            )
        },
    }


def jobs():
    return [(k, h, s) for k, v in SPLIT.items() for s in v for h in HEROES]


def path(job):
    _, h, s = job
    return ROOT / f"{h}-{s}.z"


def collect(h, s):
    c, e = play.settings("guard", h, s, False)
    e.update(SPIRE_STREAM="133410000", SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["practice"] or g["restart62"] or len(g["trace54"]) != g["end"]:
        raise ValueError("not natural")
    probes = [row for row in g["probes51"] if row[3] == 2]
    if [r[0] for r in probes] != [
        i for i, (t, _, n) in enumerate(g["trace54"]) if t == 2 and n > 1
    ]:
        raise ValueError("missing secondary decisions")
    out = {"menus": len(probes)}
    if not probes:
        return out
    j, idx, turn, kind, act, scores, a, b = Random(133 ^ s).choice(probes)
    typ, chosen, n = g["trace54"][j]
    if a is not None or b is not None or typ != kind or n < 2:
        raise ValueError("bad intervention")
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "sweep"
        c[5:7] = ["sweep", p, str(j)]
        e.update(SPIRE_REPS53=str(REPS + 1), SPIRE_FORK53="2")
        base, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        row = next(x for x in decode(p) if x["index"] == j)
    if (
        base["trace54"] != g["trace54"]
        or row["dtype"] != 2
        or not row["is_combat"]
        or not row["sample"]
        or row["a"] != chosen
        or row["n_classes"] != n
        or [r["fork"] for r in arms]
        != [[j, act, rep, k, n] for rep in range(REPS + 1) for k in range(n)]
        or any(g[k] != arms[chosen][k] for k in ("won", "floor", "deck", "bosses"))
        or any(x["restart62"] or x["retry"] or x["practice"] for x in arms)
        or any(
            x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(idx) for x in arms
        )
    ):
        raise ValueError("invalid replay")
    out.update(options=n, act=act, turn=turn, censored=any("cap" in x for x in arms))
    if not out["censored"]:
        row["edge"] = np.zeros((n, 10), dtype=np.float32)
        row["edge"][:, 0] = offset(scores)
        ys = [evaluate(x["bosses"], idx, x["won"], act) for x in arms[n:]]
        out.update(row=freeze(row), values=np.asarray(ys).reshape(REPS, n, 8).tolist())
    return out


def one(job):
    path_ = path(job)
    if not path_.exists():
        save(path_, dict(job=job, **collect(*job[1:])))
    d = read(path_)
    if tuple(d["job"]) != job:
        raise ValueError("wrong cohort")
    return digest(path_), Counter(
        openings=1,
        menus=d["menus"],
        sampled=int(d["menus"] > 0),
        usable=int("row" in d),
        actions=d.get("options", 0),
        sweeps=d.get("options", 0) * REPS,
        censored=int(d.get("censored", False)),
    )


def main(n):
    start = origin()
    guard(ROOT, start)
    doc = {"inputs": start, "hashes": [], "counts": {}}
    with ProcessPoolExecutor(n) as pool:
        for job, (sha, stats) in zip(jobs(), pool.map(one, jobs()), strict=True):
            doc["counts"].setdefault("/".join(job[:2]), Counter()).update(stats)
            doc["hashes"].append(sha)
            if len(doc["hashes"]) % 32 == 0:
                print(len(doc["hashes"]), len(jobs()), flush=True)
    if start != origin():
        raise ValueError("changed pilot")
    INDEX.write_text(encode(doc) + "\n")
    print(doc["counts"], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
