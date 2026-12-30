"""Match Act 1 and Act 2 intervention roots on a common self-play opening."""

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
from g86_bank import BANK, read
from g98_play import BASE, TEST, navdir, route, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

FOLDER = BASE / "battles"
INDEX = BASE / "positions.jsonl"
REPS = 3
COUNT = 72
HOLD = 24


def positions(r, act):
    actions, gates = r["actions"], r["gates"]
    rows = []
    for i, (at, a, _, f, _) in enumerate(gates):
        if a != act or f is None:
            continue
        end = gates[i + 1][0] if i + 1 < len(gates) else len(actions)
        rows.extend(
            j for j in range(at, end) if actions[j][0] in (1, 2) and actions[j][2] > 1
        )
    return rows


def jobs():
    rows = read()
    rng = Random(981753)
    rng.shuffle(rows)
    pairs = []
    for h in HEROES:
        count = 0
        for r in rows:
            if r["hero"] != h:
                continue
            acts = [positions(r, a) for a in (1, 2)]
            if min(map(len, acts)) < 3:
                continue
            s = r["opening"]
            if s in TEST:
                raise ValueError("reserved opening")
            for act, ids in enumerate(acts, 1):
                # Three distinct decision depths per act, chosen without consulting any outcome.
                for t in range(3):
                    j = rng.choice(ids[t * len(ids) // 3 : (t + 1) * len(ids) // 3])
                    pairs.append(
                        (
                            "train" if count < COUNT else "hold",
                            h,
                            s,
                            act,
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
        "parent": stamp("practice"),
        "navigation": digest(navdir("fixed") / "build.e2ew"),
        "code": digest(Path(__file__)),
        "paths": digest(BANK),
        "streams": REPS,
    }


def path(j):
    return FOLDER / f"{j[2]}-{j[3]}-{j[4]}.npz"


def collect(job):
    _, h, s, act, t, cut = job
    j = len(cut)
    c, e = settings("practice", h, s, False)
    route(e, "fixed")
    e.update(
        SPIRE_TRAIL54="1",
        SPIRE_FORK53="1,2",
        SPIRE_REPS53=str(REPS),
        SPIRE_PREFIX62=json.dumps(cut, separators=(",", ":")),
        SPIRE_STREAM=str(98000000 + s + 11451 * t),
    )
    with TemporaryDirectory(dir=FOLDER) as td:
        p = Path(td) / "rows"
        c[5:7] = ["sweep", p, str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        row = next(decode(p))
    f = offset(g, j, True)
    n = row["n_classes"]
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or not row["is_combat"]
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
            a["bosses"][str(f)]["act"] != act
            or a["restart62"]
            or any(g["bosses"][str(i)] != a["bosses"][str(i)] for i in range(f))
            for a in arms
        )
    ):
        raise ValueError(("unmatched intervention", h, s, j))
    values = []
    for a in arms:
        b = a["bosses"][str(f)]
        u = scalar(credit(b, limit=window(b, True))[0])
        values.append([int(b["cleared"]), u, int("cap" not in a)])
    y = np.array(values, dtype=float).reshape(REPS, n, 3)
    if not (np.isfinite(y).all() and (y >= 0).all() and (y <= 1).all()):
        raise ValueError("invalid score")
    p = path(job)
    np.savez_compressed(p, **row, returns=y)
    return digest(p)


def load(part=None, act=None, workers=0):
    tasks = jobs()
    source = lock()
    FOLDER.mkdir(exist_ok=True)
    out = INDEX if INDEX.exists() else INDEX.with_suffix(".partial")
    known = []
    if out.exists():
        with out.open() as f:
            if json.loads(next(f)) != source:
                raise ValueError("simulator changed")
            known = list(map(json.loads, f))
    if len(known) != len(tasks):
        if not workers or out == INDEX:
            raise ValueError("missing positions")
        with ProcessPoolExecutor(workers) as pool, out.open("a") as f:
            if not f.tell():
                print(encode(source), file=f, flush=True)
            for i, value in enumerate(
                pool.map(collect, tasks[len(known) :]), len(known)
            ):
                v = [*tasks[i][:5], value]
                known.append(v)
                print(encode(v), file=f, flush=True)
                if len(known) % 48 == 0:
                    print(len(known), flush=True)
    data = []
    for rec, job in zip(known, tasks, strict=True):
        if list(job[:5]) != rec[:5]:
            raise ValueError("order")
        if act is not None and act != job[3] or part is not None and part != job[0]:
            continue
        p = path(job)
        if digest(p) != rec[5]:
            raise ValueError("changed inputs")
        if part:
            with np.load(p, allow_pickle=False) as z:
                r = {k: v.item() if not v.ndim else v for k, v in z.items()}
            data.append(dict(r, hero=job[1], opening=job[2], act=job[3], depth=job[4]))
    if INDEX != out:
        out.replace(INDEX)
    return data


if __name__ == "__main__":
    load(workers=int(sys.argv[1]))
