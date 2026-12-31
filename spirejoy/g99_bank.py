"""Matched early and late reward menus from scratch self-play, without pick labels."""

import json
import sys
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g98_bank as storage
from g26_eval import HEROES
from g53_screen import execute
from g86_bank import BANK, read
from g98_play import settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g99")
FOLDER = BASE / "menus"
INDEX = BASE / "menus.jsonl"
REPS = 3
COUNT = 72
HOLD = 24


def positions(r, act):
    gates = r["gates"]
    return [
        i
        for i, (d, _, n) in enumerate(r["actions"])
        if d == 10 and n > 1 and next(t[1] for t in reversed(gates) if t[0] <= i) == act
    ]


def jobs():
    paths = read()
    rng = Random(9904251)
    rng.shuffle(paths)
    pairs = []
    for h in HEROES:
        count = 0
        for r in paths:
            if r["hero"] != h:
                continue
            choices = [positions(r, a) for a in (1, 2)]
            if min(map(len, choices)) < 2:
                continue
            for a, ids in enumerate(choices, 1):
                for t, j in enumerate(sorted(rng.sample(ids, 2))):
                    pairs.append(
                        (
                            "train" if count < COUNT else "hold",
                            h,
                            r["opening"],
                            a,
                            t,
                            r["actions"][:j],
                        )
                    )
            count += 1
            if count == COUNT + HOLD:
                break
        if count != COUNT + HOLD:
            raise ValueError((h, count))
    rng.shuffle(pairs)
    return pairs


def lock():
    return {
        "parent": stamp("fixed"),
        "paths": digest(BANK),
        "code": digest(Path(__file__)),
        "streams": REPS,
        "metric": digest(Path("joyrm/settled30.py")),
    }


def path(job):
    return FOLDER / f"{job[2]}-{job[3]}-{job[4]}.npz"


def collect(job):
    _, h, s, act, t, cut = job
    j = len(cut)
    c, e = settings("fixed", h, s, False)
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_FORK53="10",
        SPIRE_REPS53=str(REPS),
        SPIRE_PREFIX62=json.dumps(cut, separators=(",", ":")),
        SPIRE_STREAM=str(99000000 + s + 12001 * (act * 2 + t)),
    )
    with TemporaryDirectory(dir=FOLDER) as td:
        p = Path(td) / "rows"
        c[5:7] = ["sweep", p, str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        row = next(decode(p))
    n = row["n_classes"]
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or row["dtype"] != 10
        or row["is_combat"]
        or row["index"] != j
        or n < 2
        or any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        )
        or [x["fork"] for x in arms]
        != [[j, act, b, i, n] for b in range(REPS) for i in range(n)]
        or any(g[k] != arms[row["a"]][k] for k in ("bosses", "deck", "floor", "won"))
        or any(a["restart62"] for a in arms)
    ):
        raise ValueError(("unmatched draft", h, s, j, act, [x["fork"] for x in arms]))
    values = [
        [int(a["won"]), evaluate(a, full=True)["joy"], int("cap" not in a)]
        for a in arms
    ]
    y = np.array(values, dtype=float).reshape(REPS, n, 3)
    if not (np.isfinite(y).all() and (y >= 0).all() and (y <= 1).all()):
        raise ValueError("invalid score")
    p = path(job)
    np.savez_compressed(p, **row, returns=y)
    return digest(p)


def load(part=None, act=None, workers=0):
    with patch.multiple(
        storage,
        FOLDER=FOLDER,
        INDEX=INDEX,
        jobs=jobs,
        path=path,
        lock=lock,
        collect=collect,
    ):
        return storage.load(part, act, workers)


if __name__ == "__main__":
    load(workers=int(sys.argv[1]))
