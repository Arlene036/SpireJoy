"""Paired action interventions at full-information menus. No hidden draws in policy inputs."""

import json
import sys
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import g128_play as previous
from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g119_bank import context
from g128_data import freeze, thaw
from joyrm.post127 import evaluate
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g129")
PARENT = previous.folder(previous.ARMS["joint"])
SPLITS = {"train": range(310100000, 310100640), "hold": range(310500000, 310500160)}
TEST = [j + i for j in (311100000, 311300000, 311500000, 311700000) for i in range(250)]
REPS = 6


def source():
    starts = set(SPLITS["train"]) | set(SPLITS["hold"]) | set(TEST)
    if len(starts) != 1800 or min(starts) <= max(previous.TEST):
        raise ValueError("overlap")
    ref = Path("results/graph128-training.json")
    if (
        digest(PARENT / "scratch.pt")
        != json.loads(ref.read_text())["artifacts"]["joint"]["tensor"]
    ):
        raise ValueError("different parent")
    return {
        "actor": previous.stamp("joint"),
        "files": {
            str(k): digest(Path(k))
            for k in (
                "g129_bank.py",
                "GRAPH129_PLAN.md",
                "joyrm/post127.py",
                "joyrm/settled30.py",
                "g128_data.py",
                "g128_play.py",
                "g119_bank.py",
                "g55_bank.py",
                "v9_data.py",
                ref,
                PARENT / "scratch.pt",
                previous.BIN,
            )
        },
    }


def jobs(part):
    return [(part, h, s) for s in SPLITS[part] for h in HEROES]


def mark(part):
    return BASE / part / "complete.json"


def path(job):
    part, h, s = job
    return BASE / part / f"{h}-{s}.z"


def schedule(seed):
    return 1 + 2 * (seed % 4), 1 + (seed // 4) % 2, (seed // 8) % 6


def locate(g, seed):
    ordinal, act, index = schedule(seed)
    opts = [o for o in g["picks"] if o[0] == 1 and len(o[2]) > 1]
    if len(opts) >= ordinal:
        j = opts[ordinal - 1][4]
        yield "draft", j, offset(g, j, False), 1
    fights = [
        i
        for _, a, _, i, room in g["gates54"]
        if a == act and i is not None and (act == 2 or room == "boss")
    ]
    if not fights:
        return
    actions = [
        j
        for j, i, _, kind, a, *_ in g["probes51"]
        if kind == 1 and i == fights[0] and a == act
    ]
    if len(actions) > index:
        yield "combat", actions[index], fights[0], act


def sweep(cmd, env, g, path, tag, j, idx, act):
    typ, chosen, n = g["trace54"][j]
    if typ != (1 if tag == "combat" else 10) or n < 2 or idx != offset(g, j, typ == 1):
        raise ValueError("wrong intervention")
    c = cmd.copy()
    c[5:7] = ["sweep", path, str(j)]
    e = dict(env, SPIRE_REPS53=str(REPS + 1), SPIRE_FORK53=str(typ))
    base, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    row = next(x for x in decode(path) if x["index"] == j)
    if (
        base["trace54"] != g["trace54"]
        or row["dtype"] != typ
        or row["a"] != chosen
        or row["n_classes"] != n
        or [x["fork"] for x in arms]
        != [[j, act, rep, k, n] for rep in range(REPS + 1) for k in range(n)]
        or any(g[k] != arms[chosen][k] for k in ("won", "floor", "deck", "bosses"))
        or any(x["retry"] or x["practice"] or x["restart62"] for x in arms)
        or any(
            x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(idx) for x in arms
        )
    ):
        raise ValueError(("prefix or replica mismatch", tag, j, idx))
    if any("cap" in x for x in arms):
        return {"status": "censored", "n": n}
    row["edge"], p = context(g, row)
    ys = []
    for trial in arms[n:]:
        ys.append(evaluate(trial["bosses"], idx, trial["won"], act))
    return {
        "status": "complete",
        "n": n,
        "row": freeze(row),
        "prob": p.tolist(),
        "ys": np.array(ys).reshape(REPS, n, 8).tolist(),
        "act": act,
    }


def collect(h, s):
    cmd, env = previous.settings("joint", h, s, False)
    env.update(SPIRE_TRAIL54="1", SPIRE_STREAM="129010000")
    g = json.loads(execute(cmd, env).stdout)
    if g["retry"] or g["practice"] or g["restart62"] or len(g["trace54"]) != g["end"]:
        raise ValueError("invalid base")
    doc = {
        "hero": h,
        "opening": s,
        "draft": {"status": "missing"},
        "combat": {"status": "missing"},
    }
    with TemporaryDirectory() as tmp:
        for tag, j, idx, act in locate(g, s):
            doc[tag] = sweep(cmd, env, g, Path(tmp) / tag, tag, j, idx, act)
    return doc


def one(job):
    p = path(job)
    if not p.exists():
        record = collect(*job[1:])
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(zlib.compress(encode(record).encode(), 1))
        tmp.replace(p)
    else:
        record = json.loads(zlib.decompress(p.read_bytes()))
    if (record["hero"], record["opening"]) != job[1:]:
        raise ValueError("wrong job")
    c = Counter()
    for t in ("draft", "combat"):
        r = record[t]
        k = t + ("-" + str(schedule(job[2])[1]) if t == "combat" else "")
        c[k + "/" + r["status"]] += 1
        if r["status"] == "complete":
            c[t + "/options"] += r["n"]
    return digest(p), c


def records(part):
    doc = json.loads(mark(part).read_text())
    if doc["source"] != source():
        raise ValueError("changed source")
    for job, code in zip(jobs(part), doc["hashes"], strict=True):
        p = path(job)
        if digest(p) != code:
            raise ValueError("changed result")
        r = json.loads(zlib.decompress(p.read_bytes()))
        for tag in ("draft", "combat"):
            v = r[tag]
            if v["status"] == "complete":
                yield thaw(v["row"]) | {
                    "hero": job[1],
                    "opening": job[2],
                    "tag": tag,
                    "prob": np.array(v["prob"]),
                    "ys": np.array(v["ys"]),
                    "act": v["act"],
                }


def main(part, n):
    start = source()
    root = BASE / part
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "origin.json"
    if meta.exists() and start != json.loads(meta.read_text()):
        raise ValueError("stale bank")
    meta.write_text(encode(start))
    hashes = []
    stats = Counter()
    with ProcessPoolExecutor(n) as pool:
        for i, (sha, c) in enumerate(pool.map(one, jobs(part)), 1):
            hashes.append(sha)
            stats.update(c)
            if i % 64 == 0:
                print(part, i, dict(stats), flush=True)
    if start != source():
        raise ValueError("changed source")
    mark(part).write_text(encode({"source": start, "hashes": hashes, "stats": stats}))


if __name__ == "__main__":
    for part in sys.argv[2:]:
        main(part, int(sys.argv[1]))
