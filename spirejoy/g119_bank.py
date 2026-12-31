"""All legal actions at two early Act 2 decisions. Keep complete menus only."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import encode
from g53_screen import execute
from g55_bank import offset
from g56_policy import offset as bonus
from g57_context import soft
from g92_match import project
from g112_bank import start_key
from g118_bank import FIELDS, score
from g119_entries import BASE, file, load
from g119_play import settings, stamp
from v8_collect import digest
from v9_data import decode

REPS = 3
KINDS = (1, 10)


def source(part):
    return {
        "parent": stamp("parent"),
        "prefix": digest(file(part)),
        "fields": list(FIELDS),
        "code": {
            p: digest(Path(p))
            for p in (
                "g119_bank.py",
                "g118_bank.py",
                "g56_policy.py",
                "joyrm/earned111.py",
                "joyrm/settled30.py",
                "v9_data.py",
            )
        },
    }


def path(part, t, kind):
    return BASE / part / f"{t['hero']}-{t['opening']}-{kind}.npz"


def decisions(g, t):
    c = g["restart62"]
    j0 = t["opening"] % 5
    for j, i, _, d, a, *_ in g["probes51"]:
        if j >= c and d == 1 and a == 2:
            if j0:
                j0 -= 1
                continue
            yield 1, j, i
            break
    for a, _, o, _, j in g["picks"]:
        if j >= c and a == 2 and len(o) > 1:
            yield 10, j, offset(g, j, False)
            break


def context(g, r):
    j = r["index"]
    if r["dtype"] == 1:
        probe = next(v for v in g["probes51"] if v[0] == j)
        if probe[6:] != [None, None]:
            raise ValueError("not stochastic")
        edge = np.zeros((r["n_classes"], 10), np.float32)
        edge[:, 0] = bonus(probe[5])
        return edge, soft(np.array(r["logits"]))
    _, _, _, raw, edge, actual = next(x for x in g["kg"] if x[0] == j)
    prob = project(raw, edge, r["cls_kind"] == 17, 1)
    if max(abs(prob - soft(np.array(actual)))) > 3e-6:
        raise ValueError("wrong graph")
    return edge, prob


def sweep(c, e, g, kind, j, idx, dst):
    if offset(g, j, kind == 1) != idx:
        raise ValueError("wrong battle")
    typ, taken, n = g["trace54"][j]
    with TemporaryDirectory() as folder:
        p = Path(folder) / "fork"
        cmd = c.copy()
        cmd[5:7] = ["sweep", p, str(j)]
        env = dict(e, SPIRE_REPS53=str(REPS + 1), SPIRE_FORK53=str(kind))
        base, *arms = map(json.loads, execute(cmd, env).stdout.splitlines())
        r = next(x for x in decode(p) if x["index"] == j)
    if (
        base["trace54"] != g["trace54"]
        or typ != kind
        or r["dtype"] != kind
        or n != r["n_classes"]
        or taken != r["a"]
        or [x["fork"] for x in arms]
        != [[j, 2, u, i, n] for u in range(REPS + 1) for i in range(n)]
        or any(g[k] != arms[taken][k] for k in ("won", "floor", "deck", "bosses"))
        or any(x["practice"] or x["retry"] or x["restart62"] for x in arms)
        or any(
            x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(idx) for x in arms
        )
    ):
        raise ValueError(("invalid fork", str(dst), j))
    if any("cap" in x for x in arms):
        return "cap"
    edge, p = context(g, r)
    ys = np.array([score(x, idx, 2, j) for x in arms[n:]]).reshape(REPS, n, len(FIELDS))
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **r, edge=edge, prob=p, results=ys)
    tmp.replace(dst)
    return digest(dst)


def collect(job):
    part, t = job
    if all(path(part, t, k).exists() for k in KINDS):
        return [digest(path(part, t, k)) for k in KINDS]
    c, e = settings("parent", t["hero"], t["opening"], False)
    e.update(
        SPIRE_STREAM="119010000", SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(t["cut"])
    )
    g = json.loads(execute(c, e).stdout)
    j = g["restart62"]
    if (
        j != len(t["cut"])
        or g["trace54"][:j] != t["cut"]
        or g["retry"]
        or g["practice"]
        or start_key(g["bosses"][str(t["first"])]) != t["key"]
    ):
        raise ValueError("invalid entry")
    codes = {}
    for kind, j, idx in decisions(g, t):
        dst = path(part, t, kind)
        codes[kind] = digest(dst) if dst.exists() else sweep(c, e, g, kind, j, idx, dst)
    return [codes.get(k, "none") for k in KINDS]


def rows(part):
    d = json.loads((BASE / part / "complete.json").read_text())
    if d["source"] != source(part):
        raise ValueError("data changed")
    for t, codes in zip(load(part), d["files"], strict=True):
        for kind, code in zip(KINDS, codes, strict=True):
            if code in ("cap", "none"):
                continue
            p = path(part, t, kind)
            if code != digest(p):
                raise ValueError("bad record")
            with np.load(p) as data:
                r = {k: v.item() if not v.ndim else v for k, v in data.items()}
            if r["dtype"] != kind or r["results"].shape != (
                REPS,
                r["n_classes"],
                len(FIELDS),
            ):
                raise ValueError("wrong menu")
            yield dict(r, hero=t["hero"], opening=t["opening"])


def main(part, n):
    root = BASE / part
    root.mkdir(exist_ok=True, parents=True)
    before = source(part)
    mark = root / "origin.json"
    if mark.exists() and json.loads(mark.read_text()) != before:
        raise ValueError("stale origin")
    mark.write_text(encode(before))
    tasks = load(part)
    files = []
    with ProcessPoolExecutor(n) as pool:
        for i, v in enumerate(pool.map(collect, [(part, t) for t in tasks]), 1):
            files.append(v)
            if i % 16 == 0:
                print(part, i, flush=True)
    if before != source(part):
        raise ValueError("changed input")
    (root / "complete.json").write_text(encode({"source": before, "files": files}))
    print(Counter((r["hero"], r["dtype"]) for r in rows(part)), flush=True)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        main(k, int(sys.argv[1]))
