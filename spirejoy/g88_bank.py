"""A combat-only training bank. No human actions or pick targets."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g86_bank import BANK, read
from g87_play import settings, stamp
from g87_schedule import FROZEN, curriculum
from v8_collect import digest
from v9_data import decode

ROOT = Path("runs/g88/practice")
INDEX = ROOT.parent / "practice.jsonl"
OUT = Path("results/graph88-bank.json")
STRATA = ("boss", "elite", "monster")
COUNT = 512


def position(r, room):
    order = 4 if room == "monster" else 1
    gates = r["gates"]
    decision = 3 + (r["opening"] // 2) % 7
    for i, (j, a, _, f, k) in enumerate(gates):
        if a != 1 or f is None or k != room:
            continue
        order -= 1
        if order:
            continue
        end = gates[i + 1][0] if i + 1 < len(gates) else len(r["actions"])
        n = 0
        for t in range(j, end):
            dt, _, choices = r["actions"][t]
            if dt in (1, 2) and choices > 1:
                n += 1
                if n == decision:
                    return t
        break
    return None


def jobs():
    paths = read()
    used = {x[1] for batch in curriculum() for x in batch}
    groups = []
    for room in STRATA:
        for hero in HEROES:
            group = []
            for r in paths:
                s = r["opening"]
                if r["hero"] != hero or s in used:
                    continue
                t = position(r, room)
                if t is None:
                    continue
                used.add(s)
                group.append((hero, s, room, r["actions"][:t]))
                if len(group) == COUNT:
                    break
            if len(group) != COUNT:
                raise ValueError((hero, room, len(group)))
            groups.append(group)
    return [job for batch in zip(*groups, strict=True) for job in batch]


def trial(job):
    h, s, room, cut = job
    j = len(cut)
    cmd, env = settings("middle", h, s, False)
    env.update(
        SPIRE_TRAIL54="1",
        SPIRE_STREAM=str(88000000 + s - 213100000),
        SPIRE_PREFIX62=json.dumps(cut, separators=(",", ":")),
        SPIRE_FORK53="1,2",
        SPIRE_REPS53="1",
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        p = Path(tmp) / "rows"
        cmd[5:7] = ["sweep", p, str(j)]
        g, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        row = next(decode(p))
    f = offset(g, j, True)
    n = row["n_classes"]
    if (
        g["trace54"][:j] != cut
        or g["restart62"] != j
        or not row["is_combat"]
        or n < 2
        or row["index"] != j
        or any(
            x["retry"] or x["practice"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        )
        or [a["fork"] for a in arms] != [[j, 1, 0, i, n] for i in range(n)]
        or any(
            a["restart62"]
            or a["bosses"][str(f)]["room"] != room
            or any(a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f))
            for a in arms
        )
        or any(arms[row["a"]][t] != g[t] for t in ("bosses", "won", "deck", "floor"))
    ):
        raise ValueError("mismatched continuation")
    results = [
        None if "cap" in a else int(a["bosses"][str(f)]["cleared"]) for a in arms
    ]
    status = (
        "unknown"
        if None in results
        else "live"
        if len(set(results)) > 1
        else "won"
        if results[0]
        else "lost"
    )
    proof = None
    if status == "live":
        path = ROOT / f"{s}.npz"
        np.savez_compressed(path, **row)
        proof = digest(path)
    return {
        "hero": h,
        "opening": s,
        "room": room,
        "at": j,
        "n": n,
        "status": status,
        "results": results,
        "digest": proof,
    }


def lock():
    return {
        "code": digest(Path(__file__)),
        "plan": digest(Path("GRAPH88_PLAN.md")),
        "actor": stamp("middle"),
        "schedule": digest(FROZEN),
        "bank": digest(BANK),
    }


def load(workers=0):
    tasks = jobs()
    source = lock()
    tmp = INDEX if INDEX.exists() else INDEX.with_suffix(".partial")
    rows = []
    if tmp.exists():
        with tmp.open() as f:
            if json.loads(next(f)) != source:
                raise ValueError("source changed")
            rows = list(map(json.loads, f))
    if len(rows) != len(tasks):
        if not workers or tmp == INDEX:
            raise ValueError("incomplete")
        ROOT.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(workers) as pool, tmp.open("a") as f:
            if not rows and not f.tell():
                print(encode(source), file=f)
            for row in pool.map(trial, tasks[len(rows) :]):
                rows.append(row)
                print(encode(row), file=f, flush=True)
                if len(rows) % 192 == 0:
                    print(len(rows), flush=True)
    for r, (h, s, room, cut) in zip(rows, tasks, strict=True):
        if (h, s, room, len(cut)) != (
            r["hero"],
            r["opening"],
            r["room"],
            r["at"],
        ) or len(r["results"]) != r["n"]:
            raise ValueError("swapped root")
        if r["status"] == "live" and digest(ROOT / f"{s}.npz") != r["digest"]:
            raise ValueError("changed combat data")
    if tmp != INDEX:
        tmp.replace(INDEX)
    return rows


def brief(rows):
    table = {}
    for r in rows:
        table.setdefault(r["hero"] + "/" + r["room"], Counter()).update(
            {"menus": 1, "options": r["n"], r["status"]: 1}
        )
    return table


def subset(rows, width, i):
    if width not in (2, 8) or not 0 <= i < 64:
        raise ValueError("wrong budget")
    return rows[48 * i : 48 * i + width * 6]


if __name__ == "__main__":
    data = load(int(sys.argv[1]))
    report = {
        "inputs": lock(),
        "index": digest(INDEX),
        "arms": {
            k: brief([r for i in range(64) for r in subset(data, n, i)])
            for k, n in (("broad", 2), ("dense", 8))
        },
    }
    OUT.write_text(encode(report) + "\n")
    print(report["arms"], flush=True)
