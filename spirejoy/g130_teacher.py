"""Sample the frozen parent search policy on its own training trajectories."""

import json
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

import g129_bank as bank
import g130_play as play
from g26_eval import encode
from g53_screen import execute
from g56_policy import offset
from g128_data import freeze, thaw
from v8_collect import digest
from v9_data import decode

ROOT = play.BASE / "teacher"
INDEX = ROOT / "index.json"
LIMIT = 24


def schedule(probes, opening, maximum=LIMIT):
    """Allocate one at a time to each reached act, reusing unused quota."""
    groups = defaultdict(list)
    for j, _, _, kind, act, *_ in probes:
        if kind == 1:
            groups[act].append(j)
    rng = Random(opening)
    for bucket in groups.values():
        rng.shuffle(bucket)
    keep = []
    while len(keep) < maximum and any(groups.values()):
        for act in sorted(groups):
            if groups[act] and len(keep) < maximum:
                keep.append(groups[act].pop())
    if len(set(keep)) != len(keep):
        raise ValueError("duplicate index")
    return set(keep)


def source():
    return {
        "actor": play.stamp("parent"),
        "bank": digest(bank.mark("train")),
        "limit": LIMIT,
        "inputs": {
            f: digest(Path(f))
            for f in ("g130_teacher.py", "g56_policy.py", "g128_data.py", "v9_data.py")
        },
    }


def file(job):
    _, h, s = job
    return ROOT / f"{h}-{s}.z"


def collect(job):
    _, h, s = job
    c, e = play.settings("parent", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM="129010000")
    with TemporaryDirectory() as tmp:
        p = Path(tmp) / "raw"
        c[5:7] = ["trace-cal", p]
        g = json.loads(execute(c, e).stdout)
        if (
            g["retry"]
            or g["restart62"]
            or g["practice"]
            or g["end"] != len(g["trace54"])
        ):
            raise ValueError("invalid start")
        probes = {a[0]: a for a in g["probes51"]}
        keep = schedule(probes.values(), s)
        items = []
        for r in decode(p):
            j = r["index"]
            if j not in keep:
                continue
            _, i, _, kind, act, matrix, a, b = probes[j]
            if (
                a is not None
                or b is not None
                or not r["sample"]
                or not r["is_combat"]
                or r["dtype"] != kind
                or g["trace54"][j] != [kind, r["a"], r["n_classes"]]
            ):
                raise ValueError("teacher mismatch")
            battle = g["bosses"][str(i)]
            if act != battle["act"]:
                raise ValueError("wrong act")
            r["edge"] = np.zeros((r["n_classes"], 10), dtype=np.float32)
            r["edge"][:, 0] = offset(matrix)
            items.append([act, battle["room"], freeze(r)])
            keep.remove(j)
        if keep:
            raise ValueError("missing teacher menu")
        return {"job": job, "items": items, "cap": bool("cap" in g)}


def one(job):
    p = file(job)
    if p.exists():
        r = json.loads(zlib.decompress(p.read_bytes()))
    else:
        r = collect(job)
        temp = p.with_suffix(".tmp")
        temp.write_bytes(zlib.compress(encode(r).encode(), 1))
        temp.replace(p)
    if tuple(r["job"]) != job:
        raise ValueError("wrong opening")
    stats = Counter(starts=1, menus=len(r["items"]), caps=int(r["cap"]))
    for act, room, v in r["items"]:
        stats[f"act{act}"] += 1
        stats[room] += 1
        stats["options"] += v["n_classes"]
    return digest(p), stats


def stream():
    index = json.loads(INDEX.read_text())
    if index["source"] != source():
        raise ValueError("stale inputs")
    for job, code in zip(bank.jobs("train"), index["hashes"], strict=True):
        f = file(job)
        if code != digest(f):
            raise ValueError("changed teacher record")
        r = json.loads(zlib.decompress(f.read_bytes()))
        if tuple(r["job"]) != job:
            raise ValueError("wrong teacher opening")
        for act, room, v in r["items"]:
            yield thaw(v)


def main(n):
    ROOT.mkdir(exist_ok=True, parents=True)
    origin = source()
    start = ROOT / "origin.json"
    if start.exists() and json.loads(start.read_text()) != origin:
        raise ValueError("inputs changed")
    start.write_text(encode(origin))
    jobs = bank.jobs("train")
    codes = []
    counts = defaultdict(Counter)
    with ProcessPoolExecutor(n) as pool:
        for job, (sha, c) in zip(jobs, pool.map(one, jobs), strict=True):
            codes.append(sha)
            counts[job[1]].update(c)
            if len(codes) % 128 == 0:
                print(len(codes), dict(counts), flush=True)
    if origin != source():
        raise ValueError("drift")
    INDEX.write_text(encode({"source": origin, "hashes": codes, "totals": counts}))


if __name__ == "__main__":
    main(int(sys.argv[1]))
