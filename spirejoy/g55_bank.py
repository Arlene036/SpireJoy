"""Paired full continuations. One sample per decision family per new opening."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g54_eval import execute
from g54_play import settings, stamp
from joyrm.settled30 import credit, evaluate, window
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g55")
SPLITS = {"train": (150100000, 640, 2), "panel": (150300000, 160, 3)}
TEST = [b + i for b in (151100000, 151300000, 151500000, 151700000) for i in range(250)]
FIELDS = ("win", "joy", "clear1", "clear2", "clear3", "boss", "chain", "flow", "reuse")


def source():
    return {
        "actor": stamp("team"),
        "code": digest(Path(__file__)),
        "plan": digest(Path("GRAPH55_PLAN.md")),
        "fields": list(FIELDS),
    }


def tasks(part):
    start, n, _ = SPLITS[part]
    return [
        (part, h, start + i, k)
        for i in range(n)
        for h in HEROES
        for k in ("draft", "combat")
    ]


def name(t):
    part, h, s, k = t
    return BASE / part / f"{h}-{s}-{k}.npz"


def offset(g, index, combat):
    visits = [r[3] for r in g["gates54"] if r[0] <= index and r[3] is not None]
    if visits != list(range(len(visits))):
        raise ValueError("nonconsecutive combat IDs")
    active = next(r[3] for r in reversed(g["gates54"]) if r[0] <= index)
    if combat != (active is not None):
        raise ValueError("wrong decision family")
    return len(visits) - int(combat)


def future(battles, won):
    cleared = sum(int(b["cleared"]) for b in battles[:3])
    boss = next((int(b["cleared"]) for b in battles if b["room"] == "boss"), int(won))
    return [int(cleared >= n or won) for n in (1, 2, 3)] + [boss]


def pay(g, first):
    v = evaluate(g, full=True)
    suffix = [g["bosses"][str(i)] for i in range(first, len(g["bosses"]))]
    scores = [credit(b, limit=window(b, True))[0] for b in suffix[:3]]
    return [
        v["won"],
        v["joy"],
        *future(suffix, v["won"]),
        *[sum(x[k] for x in scores) / max(len(scores), 1) for k in FIELDS[-3:]],
    ]


def collect(t):
    part, h, s, k = t
    combat = k == "combat"
    reps = SPLITS[part][2]
    path = name(t)
    if path.exists():
        with np.load(path) as a:
            if a["task"].item() != encode(t):
                raise ValueError("foreign record")
        return digest(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        p = Path(tmp) / "trace"
        cmd, e = settings("team", h, s, False)
        cmd[5:7] = ["sweep", p]
        e.update(
            SPIRE_TRAIL54="1",
            SPIRE_REPS53=str(reps),
            SPIRE_FORK53="1,2" if combat else "10",
        )
        g, *arms = map(json.loads, execute(cmd, e).stdout.splitlines())
        if any(
            x["practice"] or x["retry"] or ("cap" in x and x["cap"][0] != "turns")
            for x in [g, *arms]
        ):
            raise ValueError("invalid game")
        if any("cap" in x for x in [g, *arms]):
            return "cap"
        if not arms:
            if any(
                n > 1 and kind in ((1, 2) if combat else (10,))
                for kind, a, n in g["trace54"]
            ):
                raise ValueError("unsampled")
            return "none"
        j, act, _, _, n = arms[0]["fork"]
        r = next(row for row in decode(p) if row["index"] == j)
        if (
            [x["fork"] for x in arms]
            != [[j, act, u, a, n] for u in range(reps) for a in range(n)]
            or r["n_classes"] != n
            or bool(r["is_combat"]) != combat
        ):
            raise ValueError("incomplete menu")
        if any(g[v] != arms[r["a"]][v] for v in ("bosses", "deck", "won", "floor")):
            raise ValueError("factual failure")
        first = offset(g, j, combat)
        if combat:
            probe = next(x for x in g["probes51"] if x[0] == j)
            if probe[1] != first or probe[-1] != r["a"]:
                raise ValueError("wrong fight")
            r["local"] = np.asarray(probe[5]).mean(0)
        else:
            r["edge"] = next(x[4] for x in g["kg"] if x[0] == j)
        for x in arms:
            if any(x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(first)):
                raise ValueError("changed earlier fight")
        table = np.array([pay(x, first) for x in arms]).reshape(reps, n, len(FIELDS))
        tmpfile = Path(tmp) / "row.npz"
        np.savez_compressed(tmpfile, **r, task=encode(t), act=act, returns=table)
        tmpfile.replace(path)
        return digest(path)


def rows(part):
    record = json.loads((BASE / part / "complete.json").read_text())
    if record["source"] != source():
        raise ValueError("changed sources")
    for t, code in zip(tasks(part), record["files"], strict=True):
        if code in ("cap", "none"):
            continue
        path = name(t)
        if digest(path) != code:
            raise ValueError("data changed")
        with np.load(path) as x:
            row = {k: v.item() if v.ndim == 0 else v for k, v in x.items()}
        if row.pop("task") != encode(t):
            raise ValueError("unmatched address")
        yield dict(row, hero=t[1], opening=t[2], kind=t[3])


def main(part, workers):
    root = BASE / part
    root.mkdir(exist_ok=True, parents=True)
    start = source()
    marker = root / "origin.json"
    if marker.exists() and json.loads(marker.read_text()) != start:
        raise ValueError("incompatible source")
    marker.write_text(encode(start))
    out = []
    with ProcessPoolExecutor(workers) as pool:
        for i, v in enumerate(pool.map(collect, tasks(part)), 1):
            out.append(v)
            if i % 64 == 0:
                print(part, i, out.count("cap"), out.count("none"), flush=True)
    if start != source():
        raise ValueError("changed source")
    (root / "complete.json").write_text(encode({"source": start, "files": out}))


if __name__ == "__main__":
    for part in sys.argv[2:]:
        main(part, int(sys.argv[1]))
