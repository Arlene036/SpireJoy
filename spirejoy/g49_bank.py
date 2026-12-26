"""Natural self-play screen. Every opening has one attempt, at A10."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g48_data import setup
from g48_play import model
from g48_runner import BIN
from v8_collect import digest

BASE = Path("runs/g49")
SOURCE = "coldRef48"
BANK = {"train": (139100000, 3072), "panel": (139200000, 768)}
TEST = [s + i for s in (139306000, 139502000, 139705000, 139901000) for i in range(250)]
STREAM = 49279


def actor(h, s, mode, path, binary):
    cmd, env = setup(h, s, STREAM, mode, path, binary)
    env["SPIRE_TEMP47"] = "0.45"
    return cmd, env


def summary(g):
    return [
        g["floor"],
        int(g["won"]),
        [
            [int(j), v["act"], v["room"], int(v["cleared"])]
            for j, v in sorted(g["bosses"].items(), key=lambda x: int(x[0]))
        ],
        int("cap" in g),
    ]


def run(task):
    h, s = task
    cmd, env = actor(h, s, "cal", "-", BIN)
    g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
    return [s, h, *summary(g)]


def jobs(key):
    s, n = BANK[key]
    return [(h, s + i) for i in range(n) for h in HEROES]


def lock():
    files = (
        "g49_bank.py",
        "GRAPH49_PLAN.md",
        "g48_data.py",
        "g48_play.py",
        "g48_runner.py",
    )
    return {
        "model": model(SOURCE),
        "bin": digest(BIN),
        "files": {k: digest(Path(k)) for k in files},
        "stream": STREAM,
    }


def bank(key, *, partial=False):
    name = BASE / (key + (".partial" if partial else ".jsonl"))
    with name.open() as f:
        if json.loads(next(f)) != lock():
            raise ValueError("screening policy changed")
        rows = list(map(json.loads, f))
    tasks = jobs(key)
    if [(x[1], x[0]) for x in rows] != (tasks[: len(rows)] if partial else tasks):
        raise ValueError("screening openings changed")
    return rows


def screen(key, threads):
    BASE.mkdir(exist_ok=True, parents=True)
    dest = BASE / (key + ".jsonl")
    if dest.exists():
        return bank(key)
    tmp = dest.with_suffix(".partial")
    seen = bank(key, partial=True) if tmp.exists() else []
    stamp = lock()
    with ThreadPoolExecutor(threads) as pool, tmp.open("a") as f:
        if not seen and not f.tell():
            print(encode(stamp), file=f)
        for i, row in enumerate(pool.map(run, jobs(key)[len(seen) :]), len(seen) + 1):
            print(encode(row), file=f, flush=True)
            if i % 512 == 0:
                print(key, i, flush=True)
    if lock() != stamp:
        raise ValueError("policy changed")
    tmp.replace(dest)
    return bank(key)


if __name__ == "__main__":
    for split in sys.argv[2:]:
        screen(split, int(sys.argv[1]))
