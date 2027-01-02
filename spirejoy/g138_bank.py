"""Natural state sample for out-of-sample reward menus and combat forks."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import g136_bank as fork
import g137_play as prev
from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g131_open import guard, read, save
from v8_collect import digest

ROOT = Path("runs/g138")
PARTS = {"train": range(332100000, 332100256), "hold": range(332200000, 332200128)}
TEST = [b + i for b in (333100000, 333300000, 333500000, 333700000) for i in range(250)]
STREAM = 138001000


def mark(part):
    return ROOT / "bank" / part / "index.json"


def source():
    starts = [*PARTS["train"], *PARTS["hold"], *TEST]
    if len(set(starts)) != len(starts) or min(starts) <= max(prev.TEST):
        raise ValueError("overlap")
    return {
        "actor": prev.stamp("guard"),
        "files": {
            str(p): digest(Path(p))
            for p in (
                "GRAPH138_PLAN.md",
                "g138_bank.py",
                "g136_bank.py",
                "g134_bank.py",
                "g55_bank.py",
                "g131_open.py",
                "g53_screen.py",
                "joyrm/settled30.py",
                "joyrm/post127.py",
                prev.BIN,
            )
        },
    }


def jobs(part):
    return [(part, h, s) for s in PARTS[part] for h in HEROES]


def path(job):
    part, h, s = job
    return mark(part).parent / f"{h}-{s}.z"


def select(trace, seed):
    rng = Random(seed ^ 138)
    for kind in (10, 1):
        jj = [j for j, (k, _, n) in enumerate(trace) if k == kind and n > 1]
        if jj:
            yield rng.choice(jj)


def collect(job):
    part, h, s = job
    if s not in PARTS[part]:
        raise ValueError("incorrect partition")
    c, e = prev.settings("guard", h, s, False)
    e.update(SPIRE_STREAM=str(STREAM), SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    trace = g["trace54"]
    if g["practice"] or g["retry"] or g["restart62"] or g["end"] != len(trace):
        raise ValueError("unnatural prefix")
    stats = Counter(games=1, capped_game=int("cap" in g))
    menus = []
    for j in select(trace, s):
        kind, _, n = trace[j]
        idx = offset(g, j, kind == 1)
        probe = next((p for p in g["probes51"] if p[0] == j), None)
        try:
            m, arms = fork.sweep(c, e, trace[:j], kind, n, idx, g, probe)
        except KeyError as exc:
            # post127.evaluate indexes encounters consecutively. Reject all arms
            # if even one continuation has a gap, never impute an outcome.
            tb = exc.__traceback__
            while tb.tb_next:
                tb = tb.tb_next
            frame = tb.tb_frame
            if (
                frame.f_code.co_filename.endswith("joyrm/post127.py")
                and str(exc.args[0]).isdigit()
            ):
                print(
                    "missing battle",
                    job,
                    j,
                    idx,
                    exc.args[0],
                    list(frame.f_locals["battles"]),
                    flush=True,
                )
                stats["incomplete_menus"] += 1
                continue
            raise
        if m["caps"]:
            stats["capped_menus"] += 1
            continue
        role = "draft" if kind == 10 else "combat"
        stats.update([role])
        stats["actions"] += n
        stats["wins"] += sum(x["won"] for x in arms)
        menus.append(dict(m, role=role, index=j))
    return {"job": job, "stats": stats, "menus": menus}


def one(job):
    p = path(job)
    if not p.exists():
        save(p, collect(job))
    record = read(p)
    if tuple(record["job"]) != job:
        raise ValueError("wrong start")
    return digest(p), record["stats"]


def run(part, workers):
    tasks = jobs(part)
    src = source()
    guard(mark(part).parent, src)
    hashes = []
    counts = defaultdict(Counter)
    with ProcessPoolExecutor(workers) as pool:
        for job, (sha, c) in zip(tasks, pool.map(one, tasks), strict=True):
            hashes.append(sha)
            counts[job[1]].update(c)
            if len(hashes) % 32 == 0:
                print(part, len(hashes), len(tasks), flush=True)
    result = {"source": src, "hashes": hashes, "counts": counts}
    p = mark(part)
    if src != source() or (p.exists() and json.loads(p.read_text()) != result):
        raise ValueError("changed sample")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(encode(result))
    tmp.replace(p)
    print(part, encode(counts), flush=True)


if __name__ == "__main__":
    for part in sys.argv[2:]:
        run(part, int(sys.argv[1]))
