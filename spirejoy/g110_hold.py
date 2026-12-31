"""Evaluate unseen continuations. Repeated streams are clustered by opening."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    from g57_uid import install

    install()

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g100_bank import FIELDS, labels
from g110_bank import BASE, index, load
from g110_deep import file, read
from g110_play import CELLS, settings, stamp
from v8_collect import digest

ARMS = tuple(k + t for t in ("", "_net") for k in ("parent", *CELLS))
REPS = 5
STAGES = ("draft", "first", "late")
FIELDS110 = (*FIELDS, "boss")


def points(path):
    """Last sufficiently long battle, first/late menus, last preceding reward when present."""
    a = path["actions"]
    end = len(a)
    for start, act, floor, idx, room in reversed(path["gates"]):
        if act < 2:
            break
        if idx is not None and room:
            ids = [i for i in range(start, end) if a[i][0] in (1, 2) and a[i][2] > 1]
            if len(ids) >= 3:
                before = next(
                    (
                        i
                        for i in range(start - 1, 0, -1)
                        if a[i][0] == 10 and a[i][2] > 1
                    ),
                    None,
                )
                menus = {"first": ids[0], "late": ids[3 * len(ids) // 4]}
                if before is not None:
                    menus["draft"] = before
                return [(t, a[:pos], act, floor) for t, pos in menus.items()]
        end = start
    return []


def tasks(rows):
    return [
        (r["hero"], r["opening"], t, act, floor, 110700000 + i, cut)
        for r in rows
        for t, cut, act, floor in points(r["best"])
        for i in range(REPS)
    ]


def trial(job):
    k, h, s, t, _, _, stream, cut = job
    c, e = settings(k, h, s, False)
    e.update(SPIRE_STREAM=str(stream), SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(cut))
    g = json.loads(execute(c, e).stdout)
    if (
        g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or g["end"] != len(g["trace54"])
        or g["practice"]
        or g["retry"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("failed restoration")
    start = offset(g, len(cut), t != "draft")
    boss = next(
        (
            int(b["cleared"])
            for i in range(start, len(g["bosses"]))
            if (b := g["bosses"][str(i)])["room"] == "boss"
        ),
        int(g["won"]),
    )
    return [*job[1:-1], len(cut), [*labels(g, start), boss]]


def path(k):
    return BASE / ("hold-" + k + ".json")


def lock(k):
    return {
        "held": digest(file(True)),
        "actor": stamp(k),
        "sources": {
            p: digest(Path(p))
            for p in ["g110_hold.py", "g100_bank.py", "g55_bank.py", "g57_uid.py"]
        },
    }


def one(k, jobs, pool=None):
    p = path(k)
    if not p.exists() and pool:
        results = list(pool.map(trial, [(k, *j) for j in jobs]))
        p.write_text(encode([lock(k), results]) + "\n")
    sig, results = json.loads(p.read_text())
    if sig != lock(k):
        raise ValueError("changed suffix inputs")
    data = {}
    for j, r in zip(jobs, results, strict=True):
        if (
            r[:-1] != [*j[:-1], len(j[-1])]
            or len(r[-1]) != len(FIELDS110)
            or not all(0 <= x <= 1 for x in r[-1])
        ):
            raise ValueError("wrong comparison")
        data.setdefault((j[0], j[1], j[2]), []).append(r[-1])
    if any(len(a) != REPS for a in data.values()):
        raise ValueError("incomplete")
    return data


def inventory(valid):
    out = {}
    for h in HEROES:
        stages = {}
        for kind, data in [
            ("first", load(valid)),
            ("search", load(valid)),
            ("deep", read(valid)),
        ]:
            u = [r for r in data if r["hero"] == h]
            views = [r["initial" if kind == "first" else "best"] for r in u]
            stages[kind] = {
                "openings": len(u),
                "wins": sum(v["won"] for v in views),
                "through1": sum(v["acts"] >= 1 for v in views),
                "through2": sum(v["acts"] >= 2 for v in views),
                "through3": sum(v["acts"] >= 3 for v in views),
                "max_floor": max(v["floor"] for v in views),
                "trials": sum(
                    1
                    if kind == "first"
                    else len(r["history"]) + len(r.get("attempts", []))
                    for r in u
                ),
            }
        out[h] = stages
    return out


def summarize(data, h, t):
    group = [key for key in data["parent"] if key[0] == h and key[2] == t]
    if not group:
        raise ValueError("no matched states")
    means = {}
    cells = {}
    for k in ARMS:
        a = np.array([data[k][key] for key in group], float)
        means[k] = a.mean(1)
        cells[k] = {
            key: float(v) for key, v in zip(FIELDS110, a.sum((0, 1)), strict=True)
        }
    contrasts = {}
    for suffix in ("", "_net"):
        for x, y in [
            ("full", "local"),
            ("local", "control"),
            ("control", "parent"),
            ("full", "parent"),
        ]:
            a, b = x + suffix, y + suffix
            d = means[a] - means[b]
            contrasts[a + "-" + b] = {
                f: paired(d[:, i]) for i, f in enumerate(FIELDS110)
            }
    return {
        "openings": len(group),
        "runs": len(group) * REPS,
        "sums": cells,
        "paired": contrasts,
    }


def report():
    rows = read(True)
    jobs = tasks(rows)
    data = {k: one(k, jobs) for k in ARMS}
    return {
        "held": inventory(True),
        "train": inventory(False),
        "base": digest(index(True)),
        "deep": digest(file(True)),
        "archives": {k: digest(path(k)) for k in ARMS},
        "inputs": {k: lock(k) for k in ARMS},
        "anchor_acts": {
            h: Counter(
                str(act)
                for hero, _, t, act, _, stream, _ in jobs
                if hero == h and t == "first" and stream == 110700000
            )
            for h in HEROES
        },
        "panels": {h: {t: summarize(data, h, t) for t in STAGES} for h in HEROES},
    }


if __name__ == "__main__":
    jobs = tasks(read(True))
    print(len(jobs), flush=True)
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for k in sys.argv[2:] or ARMS:
            a = one(k, jobs, pool)
            print(k, len(a), flush=True)
    if not sys.argv[2:]:
        Path("results/graph110-hold.json").write_text(encode(report()) + "\n")
