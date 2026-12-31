"""Same-opening draft and combat interventions with a frozen, self-trained continuation."""

import json
import sys
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import g98_bank as storage
from g53_screen import execute
from g55_bank import offset
from g86_bank import BANK, read
from g99_bank import jobs as drafts
from g99_play import settings, stamp
from joyrm.settled30 import credit, evaluate, scalar, window
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g100")
FOLDER = BASE / "bank"
INDEX = BASE / "roots.jsonl"
REPS = 3
DRAFT = 10
FIGHT = 1
FIELDS = ("win", "joy", "clear1", "clear2", "clear3", "output", "valid")


def labels(a, start):
    """First three consecutive battles. Reaching the final win completes shorter windows."""
    w = int(a["won"])
    battles = [
        a["bosses"][str(i)] for i in range(start, min(len(a["bosses"]), start + 3))
    ]
    cleared = sum(int(b["cleared"]) for b in battles)
    joy = evaluate(a, full=True)["joy"]
    realized = [scalar(credit(b, limit=window(b, True))[0]) for b in battles]
    return [
        w,
        joy,
        *[int(bool(w) or cleared >= n) for n in (1, 2, 3)],
        sum(realized) / max(1, len(realized)),
        int("cap" not in a),
    ]


def jobs():
    rng = Random(1000834)
    paths = {r["opening"]: r for r in read()}
    available = {}
    for part, h, s, act, _, cut in drafts():
        available.setdefault((part, h, s, act), []).append(cut)
    tasks = []
    for key, opts in available.items():
        _, h, s, a = key
        r = paths[s]
        ix = storage.positions(r, a)
        if len(opts) != 2 or not ix or h != r["hero"]:
            raise ValueError("missing paired roots")
        tasks.extend(
            [
                (*key, DRAFT, rng.choice(opts)),
                (*key, FIGHT, r["actions"][: rng.choice(ix)]),
            ]
        )
    rng.shuffle(tasks)
    return tasks


def lock():
    return {
        "actor": stamp("cold"),
        "paths": digest(BANK),
        "fields": list(FIELDS),
        "streams": REPS,
        "files": {
            str(f): digest(Path(f))
            for f in (
                Path(__file__).name,
                "g98_bank.py",
                "g99_bank.py",
                "joyrm/settled30.py",
            )
        },
    }


def path(job):
    return FOLDER / f"{job[2]}-{job[3]}-{job[4]}.npz"


def collect(job):
    _, h, s, act, t, cut = job
    j = len(cut)
    combat = t == FIGHT
    c, e = settings("cold", h, s, False)
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_FORK53="1,2" if combat else "10",
        SPIRE_REPS53=str(REPS),
        SPIRE_PREFIX62=json.dumps(cut, separators=(",", ":")),
        SPIRE_STREAM=str(100000000 + s + 10001 * (act * 2 + int(combat))),
    )
    with TemporaryDirectory(dir=FOLDER) as td:
        p = Path(td) / "rows"
        c[5:7] = ["sweep", p, str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        row = next(decode(p))
    f = offset(g, j, combat)
    n = row["n_classes"]
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or bool(row["is_combat"]) != combat
        or row["dtype"] not in ((1, 2) if combat else (10,))
        or row["index"] != j
        or n < 2
        or any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        )
        or [x["fork"] for x in arms]
        != [[j, act, b, i, n] for b in range(REPS) for i in range(n)]
        or any(g[k] != arms[row["a"]][k] for k in ("bosses", "deck", "floor", "won"))
        or any(
            a["restart62"]
            or any(a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f))
            for a in arms
        )
    ):
        raise ValueError(("unmatched", h, s, act, t, j))
    y = np.array([labels(a, f) for a in arms], dtype=float).reshape(
        REPS, n, len(FIELDS)
    )
    if not (np.isfinite(y).all() and (y >= 0).all() and (y <= 1).all()):
        raise ValueError("invalid outcomes")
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
