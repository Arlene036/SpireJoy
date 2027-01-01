"""Complete self-play by matched starting seed with independent decisions and search."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g122_salt import BIN
from g124_play import settings, stamp
from v8_collect import digest

BASE = Path("runs/g125")
ROOT = BASE / "raw"
SEEDS = list(range(302510000, 302510128))
REPS = 6
STREAM = 125010000
MARK = ROOT / "complete.json"


def source():
    return {
        "parent": stamp("parent"),
        "reps": REPS,
        "stream": STREAM,
        "openings": SEEDS,
        "engine": digest(BIN),
        "protocol": digest(Path("GRAPH125_PLAN.md")),
        "code": digest(Path(__file__)),
    }


def jobs():
    return [(h, s, i) for s in SEEDS for h in HEROES for i in range(REPS)]


def trace(job):
    return ROOT / ("{}-{}-{}.bin".format(*job))


def read(job):
    path = trace(job)
    record = json.loads(path.with_suffix(".json").read_text())
    if record["job"] != list(job) or digest(path) != record["bin"]:
        raise ValueError("stale trace")
    return record


def one(job):
    h, s, i = job
    path = trace(job)
    meta = path.with_suffix(".json")
    if not meta.exists():
        c, e = settings("parent", h, s, False)
        c[0] = BIN
        c[5:7] = ["trace-cal", path]
        e.update(
            SPIRE_STREAM=str(STREAM + i),
            SPIRE_SAMPLE122=str((STREAM + i) * 1000000007 + s),
            SPIRE_TRAIL54="1",
        )
        g = json.loads(execute(c, e).stdout)
        if (
            g["retry"]
            or g["practice"]
            or g["restart62"]
            or g["end"] != len(g["trace54"])
            or ("cap" in g and g["cap"][0] != "turns")
        ):
            raise ValueError("unexpected replay")
        record = {
            "job": job,
            "bin": digest(path),
            "combat": [[r[0], r[1], r[5]] for r in g["probes51"]],
            "draft": [[r[0], r[4]] for r in g["kg"]],
            "events": g["bosses"],
            "won": g["won"],
            "cap": g.get("cap"),
            "prefix": g["trace54"],
            "floor": g["floor"],
        }
        temp = path.with_suffix(".tmp")
        temp.write_text(encode(record))
        temp.replace(meta)
    read(job)
    return digest(meta)


def main(n):
    ROOT.mkdir(parents=True, exist_ok=True)
    origin = source()
    lock = ROOT / "origin.json"
    if lock.exists() and json.loads(lock.read_text()) != origin:
        raise ValueError("source changed")
    lock.write_text(encode(origin))
    keys = []
    with ThreadPoolExecutor(n) as pool:
        for k in pool.map(one, jobs()):
            keys.append(k)
            if len(keys) % 96 == 0 or len(keys) in (1, 12):
                print("traces", len(keys), flush=True)
    if origin != source():
        raise ValueError("source drift")
    MARK.write_text(encode({"source": origin, "files": keys}))


def verified():
    m = json.loads(MARK.read_text())
    if m["source"] != source():
        raise ValueError("different data")
    for job, d in zip(jobs(), m["files"], strict=True):
        if digest(trace(job).with_suffix(".json")) != d:
            raise ValueError("changed record")
        yield job, read(job)


if __name__ == "__main__":
    main(int(sys.argv[1]))
