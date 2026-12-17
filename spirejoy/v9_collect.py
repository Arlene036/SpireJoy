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


def recorded_actor(info):
    if info.exists():
        expected = json.loads(info.read_text())[1]
        for archived in (info.parents[1] / "actor", ROOT / "actor"):
            if archived.is_file() and expected == digest(archived):
                return archived
    return ACTOR


def collect(where, actors, starts, mode, jobs=8, *, menus=None, executable=None):
    where.mkdir(exist_ok=True, parents=True)
    info = where / "config.json"
    exe = executable if executable is not None else recorded_actor(info)
    if (
        mode in ("explore4", "explore4_all", "tail4_all", "tail4_confirm")
        and menus is None
    ):
        raise ValueError("exploration requires a locked menu grid")
    tasks = [(role, s, where / f"{role}-{s}.gz") for s in starts for role in ROLES]
    spec = [mode, *map(digest, [exe, *actors]), list(starts)]
    if menus is not None:
        if mode not in (
            "train",
            "confirm",
            "explore4",
            "explore4_all",
            "tail4_all",
            "tail4_confirm",
        ):
            raise ValueError("explicit menus require training or confirmation")
        if mode == "confirm":
            tasks = [t for t in tasks if t[:2] in menus]
        if set(menus) != {t[:2] for t in tasks}:
            raise ValueError("menu schedule does not match panel")
        spec.append([[role, s, menus[role, s]] for role, s, _ in tasks])
    meta = json.dumps(spec)
    if info.exists() and info.read_text() != meta:
        raise ValueError(f"Split or policy changed in {where}")
    info.write_text(meta)

    def run(task):
        role, s, path = task
        rows = path.with_suffix(".bin")
        if (
            path.exists()
            and (
                mode not in ("train", "panel", "explore4", "explore4_all", "tail4_all")
                or rows.exists()
            )
            and (
                mode not in ("train", "explore4", "explore4_all", "tail4_all")
                or path.with_suffix(".bin.h").exists()
            )
        ):
            return 0, 0
        a = time.monotonic()
        args = [exe, *actors, role, str(s), mode, rows]
        if menus is not None:
            args.append(json.dumps(menus[role, s]))
        out = subprocess.run(args, check=False, capture_output=True)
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
