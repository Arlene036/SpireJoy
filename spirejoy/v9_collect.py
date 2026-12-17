"""Isolated simulation splits. A parent and all its descendants stay together."""

import gzip
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

ROOT = Path("runs/v9")
PARENT = Path("runs/v8b")
ACTOR = Path("target/release/examples/v9")
ROLES = ("Ironclad", "Silent")
CAL = range(96200000, 96200160)
PANEL = range(96300000, 96300048)
TEST = range(96900000, 96901000)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def weights(where):
    return [where / f"{k}.e2ew" for k in ("build", "combat")]


def read(path):
    with gzip.open(path) as f:
        return [json.loads(line) for line in f]


def collect(where, actors, starts, mode, jobs=8):
    where.mkdir(exist_ok=True, parents=True)
    meta = json.dumps([mode, *map(digest, [ACTOR, *actors]), list(starts)])
    info = where / "config.json"
    if info.exists() and info.read_text() != meta:
        raise ValueError(f"Split or policy changed in {where}")
    info.write_text(meta)
    tasks = [(role, s, where / f"{role}-{s}.gz") for s in starts for role in ROLES]

    def run(task):
        role, s, path = task
        rows = path.with_suffix(".bin")
        if (
            path.exists()
            and (mode not in ("train", "sweep", "panel") or rows.exists())
            and (mode not in ("train", "sweep") or rows.with_suffix(".bin.h").exists())
        ):
            return 0, 0
        a = time.monotonic()
        out = subprocess.run(
            [ACTOR, *actors, role, str(s), mode, rows], check=False, capture_output=True
        )
        if out.returncode:
            raise RuntimeError((task, out.stderr.decode()[-900:]))
        games = [json.loads(line) for line in out.stdout.splitlines()]
        tmp = path.with_suffix(".part")
        tmp.write_bytes(gzip.compress(out.stdout, compresslevel=2, mtime=0))
        os.replace(tmp, path)
        n = games[-1]["end"]
        print(
            "parent",
            mode,
            role,
            s,
            len(games),
            n,
            round(time.monotonic() - a, 2),
            flush=True,
        )
        return n, len(games)

    start = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        stats = list(pool.map(run, tasks))
    print(
        "collection",
        where,
        round(time.monotonic() - start, 2),
        sum(x for x, y in stats),
        sum(y for x, y in stats),
        flush=True,
    )
    return tasks


if __name__ == "__main__":
    collect(ROOT / "cal", weights(PARENT), CAL, "cal")


def train_starts(rep, step):
    start = 96400000 + rep * 10000 + step * 16
    return range(start, start + 8)
