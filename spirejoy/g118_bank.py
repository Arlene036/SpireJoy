"""Measure all legal actions at pre-specified upstream draft menus."""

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
from g57_context import soft
from g92_match import project
from g112_bank import file, load
from g112_entries import tune
from g117_play import settings, stamp
from joyrm.earned111 import earned
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g118")
TEST = [b + i for b in (285100000, 285300000, 285500000, 285700000) for i in range(250)]
SPLITS = {"train": (284100000, 256), "hold": (284300000, 96)}
REPS = 4
FIELDS = (
    "return",
    "local",
    "three",
    "stage",
    "won",
    "J",
    "K",
    "links",
    "reuse",
    "flow",
    "peak",
    "picks",
    "skip",
)


def source(part):
    return {
        "policy": stamp("parent"),
        "prefix": digest(file(part)),
        "split": part,
        "fields": list(FIELDS),
        "sources": {
            f: digest(Path(f))
            for f in (
                "GRAPH118_PLAN.md",
                "g118_bank.py",
                "g112_entries.py",
                "g112_bank.py",
                "joyrm/earned111.py",
                "joyrm/settled30.py",
                "v9_data.py",
            )
        },
    }


def jobs(part):
    base, n = SPLITS[part]
    bank = load(part)
    for i in range(n):
        for d, h in enumerate(HEROES):
            yield h, base + 2 * i + d, 1, 1 + ((i * 7) % 11), []
            if i < len(bank[h]):
                x = bank[h][i]
                yield h, x["opening"], 2, x["first"] + 1 + (i % 3), x["cut"]


def select(g, act, lower):
    for menu in g["picks"]:
        a, f, o, _, j = menu
        if (
            a == act
            and j >= g["restart62"]
            and len(o) > 1
            and (f if a == 1 else offset(g, j, False)) >= lower
        ):
            return menu
    return None


def score(g, start, act, j):
    flights = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    rows = []
    traces = []
    for b in flights:
        axes = credit(b, limit=window(b, True))[0]
        rows.append((b["act"], b["cleared"], scalar(axes)))
        traces.append(axes)
    w = int(g["won"])
    avg = sum(v[2] for v in rows) / max(1, len(rows))
    k = earned(rows)
    three = rows[start : start + 3]
    div = max(1, len(three)) if w else 3
    local = sum(clear * (1 + joy) / 2 for _, clear, joy in three) / div
    stage = any(
        b["act"] == act and b["room"] == "boss" and b["cleared"]
        for b in flights[start:]
    )
    extra = [
        sum(x[t] for x in traces[start : start + 3]) / div
        for t in ("chain", "reuse", "flow", "burst")
    ]
    later = [o[i][0] for _, _, o, i, t in g["picks"] if t > j]
    return [
        (w + 0.90 * k + 0.10 * avg) / 2,
        local,
        int(w or sum(v[1] for v in three) == 3),
        int(stage),
        w,
        avg,
        k,
        *extra,
        len(later),
        later.count(18),
    ]


def path(part, task):
    h, s, act, _, _ = task
    return BASE / part / f"{h}-{s}-{act}.npz"


def collect(job):
    part, task = job
    h, s, act, lower, cut = task
    dst = path(part, task)
    if dst.exists():
        return digest(dst)
    c, e = settings("parent", h, s, False)
    tune(e, "saving")
    e.update(SPIRE_STREAM="118010000", SPIRE_TRAIL54="1")
    if cut:
        e["SPIRE_PREFIX62"] = encode(cut)
    g = json.loads(execute(c, e).stdout)
    if (
        g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or g["retry"]
        or g["practice"]
    ):
        raise ValueError("invalid start")
    menu = select(g, act, lower)
    if not menu:
        return "none"
    _, floor, opts, taken, j = menu
    n = len(opts)
    start = offset(g, j, False)
    with TemporaryDirectory() as folder:
        p = Path(folder) / "fork"
        c[5:7] = ["sweep", p, str(j)]
        e.update(SPIRE_REPS53=str(REPS + 1), SPIRE_FORK53="10")
        base, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        r = next(x for x in decode(p) if x["index"] == j)
    if (
        base["trace54"] != g["trace54"]
        or r["dtype"] != 10
        or r["n_classes"] != n
        or r["a"] != taken
        or list(r["cls_kind"]) != [a[0] for a in opts]
        or [x["fork"] for x in arms]
        != [[j, act, u, i, n] for u in range(REPS + 1) for i in range(n)]
        or any(g[k] != arms[taken][k] for k in ("won", "floor", "deck", "bosses"))
        or any(x["practice"] or x["retry"] or x["restart62"] for x in arms)
        or any(
            x["bosses"][str(i)] != g["bosses"][str(i)]
            for i in range(start)
            for x in arms
        )
    ):
        raise ValueError(("invalid continuation", h, s))
    if any("cap" in x for x in arms):
        return "cap"
    _, _, _, raw, edge, actual = next(x for x in g["kg"] if x[0] == j)
    take = r["cls_kind"] == 17
    ps = np.stack([project(raw, edge, take, m) for m in (0, 1, 4)])
    if max(abs(ps[1] - soft(np.array(actual)))) > 3e-6:
        raise ValueError("graph mismatch")
    ys = np.array([score(x, start, act, j) for x in arms[n:]]).reshape(
        REPS, n, len(FIELDS)
    )
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, **r, edge=edge, task=encode(task[:4]), ps=ps, results=ys, floor118=floor
    )
    tmp.replace(dst)
    return digest(dst)


def rows(part):
    ledger = json.loads((BASE / part / "complete.json").read_text())
    if ledger["source"] != source(part):
        raise ValueError("wrong actor or sampler")
    for t, code in zip(jobs(part), ledger["files"], strict=True):
        if code in ("cap", "none"):
            continue
        p = path(part, t)
        if digest(p) != code:
            raise ValueError("corrupt sample")
        with np.load(p) as data:
            r = {k: v.item() if not v.ndim else v for k, v in data.items()}
        if r.pop("task") != encode(t[:4]) or r["results"].shape != (
            REPS,
            r["n_classes"],
            len(FIELDS),
        ):
            raise ValueError("misaligned decisions")
        yield dict(r, hero=t[0], opening=t[1], act118=t[2])


def main(part, n):
    root = BASE / part
    root.mkdir(exist_ok=True, parents=True)
    before = source(part)
    mark = root / "origin.json"
    if mark.exists() and json.loads(mark.read_text()) != before:
        raise ValueError("different study")
    mark.write_text(encode(before))
    group = list(jobs(part))
    seeds = [s for _, s, *_ in group]
    if set(seeds) & set(TEST) or len(set(seeds)) != len(group):
        raise ValueError("overlap")
    files = []
    with ProcessPoolExecutor(n) as pool:
        for i, d in enumerate(pool.map(collect, [(part, t) for t in group]), 1):
            files.append(d)
            if i % 32 == 0:
                print(part, i, files.count("none"), files.count("cap"), flush=True)
    if source(part) != before:
        raise ValueError("source changed")
    (root / "complete.json").write_text(encode({"source": before, "files": files}))
    print(Counter((r["hero"], r["act118"]) for r in rows(part)), flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:]:
        main(key, int(sys.argv[1]))
