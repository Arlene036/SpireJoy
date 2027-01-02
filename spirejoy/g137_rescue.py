"""Reach new training and diagnostic states without selecting on the target fight."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g137_open as natural
from g26_eval import encode
from g131_open import guard, read, save
from g135_late import run
from v8_collect import digest

ROOT = natural.ROOT / "rescue"
STREAMS = range(137100000, 137100005)


def source(part):
    return {
        "census": natural.source(),
        "files": {
            str(p): digest(Path(p))
            for p in (
                natural.mark(part),
                "g137_rescue.py",
                "GRAPH137_PLAN.md",
                "g135_late.py",
                "g131_open.py",
            )
        },
    }


def mark(part):
    return ROOT / part / "index.json"


def path(job):
    part, h, s, _ = job
    return ROOT / part / f"{h}-{s}.z"


def jobs(part):
    index = json.loads(natural.mark(part).read_text())
    if index["source"] != natural.source():
        raise ValueError("different census")
    todo = []
    for t, (observed, sha, bosses, cap) in zip(
        natural.jobs(part), index["entries"], strict=True
    ):
        if tuple(observed) != t:
            raise ValueError("seed mismatch")
        if not cap and any(tag == "a2" for tag, i in bosses):
            todo.append((*t, sha))
    return todo


def target(g):
    return next(
        (
            i
            for i in range(len(g["bosses"]))
            if g["bosses"][str(i)]["room"] == "boss" and g["bosses"][str(i)]["act"] == 3
        ),
        None,
    )


def boundary(g):
    b = len(g["bosses"]) - 1
    if b < 0 or g["bosses"][str(b)]["cleared"]:
        return None
    j = next((p[0] for p in g["probes51"] if p[1] == b), None)
    return None if j is None else (b, j)


def restore(g, new, b, j):
    if any(new["bosses"][str(i)] != g["bosses"][str(i)] for i in range(b)):
        raise ValueError("history drift")
    if (
        new["trace54"][:j] != g["trace54"][:j]
        or new["trace54"][j][::2] != g["trace54"][j][::2]
    ):
        raise ValueError("different decision")
    if new["bosses"][str(b)]["boss"] != g["bosses"][str(b)]["boss"]:
        raise ValueError("encounter drift")
    # Forced decisions bypass logging. Join only the pre-boundary observations.
    for key, column in (("picks", 4), ("gates54", 0), ("probes51", 0)):
        new[key] = [x for x in g[key] if x[column] < j] + [
            x for x in new[key] if x[column] >= j
        ]
    return new


def collect(job):
    part, h, s, sha = job
    p = natural.path(job[:3])
    if s not in natural.PARTS[part] or digest(p) != sha:
        raise ValueError("unrecognized start")
    g = read(p)["game"]
    stats = Counter(starts=1, direct=int(target(g) is not None), tries=0)
    for stream in STREAMS:
        if target(g) is not None:
            break
        cut = boundary(g)
        if cut is None:
            stats["no_boundary"] += 1
            break
        b, j = cut
        trial = run("guard", h, s, stream, g["trace54"][:j])
        trial = restore(g, trial, b, j)
        stats["tries"] += 1
        if trial["bosses"][str(b)]["cleared"]:
            stats["advanced"] += 1
            g = trial
    idx = target(g)
    stats["reached"] = int(idx is not None)
    stats["extra"] = stats["reached"] - stats["direct"]
    return {
        "job": job,
        "stats": stats,
        "idx": idx,
        "game": g if idx is not None else None,
    }


def one(job):
    p = path(job)
    if not p.exists():
        save(p, collect(job))
    x = read(p)
    if tuple(x["job"]) != job:
        raise ValueError("different opening")
    return digest(p), x["idx"], x["stats"]


def main(part, n):
    src = source(part)
    guard(mark(part).parent, src)
    tasks = jobs(part)
    counts = defaultdict(Counter)
    records = []
    with ProcessPoolExecutor(n) as pool:
        for job, (sha, idx, stats) in zip(tasks, pool.map(one, tasks), strict=True):
            counts[job[1]].update(stats)
            records.append([job, sha, idx])
            if len(records) % 64 == 0:
                print(
                    part,
                    len(records),
                    len(tasks),
                    [c["reached"] for c in counts.values()],
                )
    result = {"source": src, "counts": counts, "entries": records}
    p = mark(part)
    if source(part) != src or (p.exists() and json.loads(p.read_text()) != result):
        raise ValueError("changed rescue")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(encode(result))
    tmp.replace(p)
    print(part, encode(counts))


if __name__ == "__main__":
    for part in sys.argv[2:]:
        main(part, int(sys.argv[1]))
