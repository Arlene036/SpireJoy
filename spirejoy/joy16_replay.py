"""Add a sparse resource ledger to fixed simulated histories and check exact replay."""

import argparse
import gzip
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import mesh_replay
from echo_observe import sequences
from joy16_observe import BINARY, ROOT
from rise_replay import actions
from v9_collect import digest, read
from wake_observe import jobs

DATA = ROOT / "ledger"


def strip(g):
    return {
        **g,
        "bosses": {
            k: {f: v for f, v in b.items() if f != "resources"}
            for k, b in g["bosses"].items()
        },
    }


@lru_cache(maxsize=1)
def observer():
    return digest(BINARY)


def replay(job):
    split, src, n = job
    path = DATA / split / src.name
    old = mesh_replay.DATA / split / src.name
    stamp = [digest(old), observer()]
    if path.exists():
        proof, *logs = read(path)
        if stamp != proof:
            raise ValueError("observation source changed")
    else:
        role, seed = src.stem.split("-")
        archive = read(src)
        rows = archive[1:] if n else archive[:1]
        choices = actions(src.with_suffix(".bin"), rows[-1]["end"])
        request = "".join(
            json.dumps(a) + "\n" for a in sequences(archive, rows, choices, n)
        )
        result = subprocess.check_output(
            [BINARY, "replay", role, seed], input=request, text=True
        )
        logs = [json.loads(line) for line in result.splitlines()]
    if [strip(g) for g in logs] != read(old)[1:]:
        raise ValueError("intervention-free replay changed a recorded event")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(
            gzip.compress(
                (json.dumps(stamp) + "\n" + result).encode(), compresslevel=1, mtime=0
            )
        )
        tmp.replace(path)
    return len(logs)


def traces(train_only=True):
    seen = Counter()
    for split, src, n in jobs():
        signature, *logs = read(DATA / split / src.name)
        if signature != [digest(mesh_replay.DATA / split / src.name), observer()]:
            raise ValueError("stale provenance cache")
        group = "original" if split == "extra" else split
        for i, g in enumerate(logs):
            train = i < (n or 1)
            if train_only and not train:
                continue
            yield group, src.stem, seen[group, src.stem], train, g
            seen[group, src.stem] += 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=4)
    a = cli.parse_args()
    total = 0
    with ThreadPoolExecutor(a.jobs) as pool:
        for j, n in enumerate(pool.map(replay, jobs())):
            total += n
            if j % 30 == 0:
                print(j, total, flush=True)
    if total != 3248:
        raise ValueError("incomplete replay")
    print("verified", total)
