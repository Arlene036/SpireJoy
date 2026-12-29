"""Self-play only. Collect entrances without filtering for survival after the entrance."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g85_play import settings, stamp
from v8_collect import digest

ROOT = Path("runs/g86")
BANK = ROOT / "paths.jsonl"
START = 213100000
COUNT = 3072


def starts():
    return [(h, START + 2 * i + j) for i in range(COUNT) for j, h in enumerate(HEROES)]


def collect(job):
    h, s = job
    cmd, env = settings("rank", h, s, False)
    env.update(SPIRE_TRAIL54="1", SPIRE_STREAM=str(86000001 + s - START))
    g = json.loads(execute(cmd, env).stdout)
    if g["practice"] or g["retry"] or g["restart62"] or g["end"] != len(g["trace54"]):
        raise ValueError("bad fresh play")
    return {
        "hero": h,
        "opening": s,
        "gates": g["gates54"],
        "actions": g["trace54"],
        "cap": int("cap" in g),
        "won": int(g["won"]),
    }


def read(n=0):
    src = {"actor": stamp("rank"), "source": digest(Path(__file__))}
    root = BANK if BANK.exists() else BANK.with_suffix(".partial")
    prev = []
    if root.exists():
        with root.open() as f:
            if json.loads(next(f)) != src:
                raise ValueError("state source changed")
            prev = list(map(json.loads, f))
    jobs = starts()
    if [(r["hero"], r["opening"]) for r in prev] != jobs[: len(prev)]:
        raise ValueError("unverified root")
    if not BANK.exists():
        if n == 0:
            raise ValueError("incomplete collection")
        with ThreadPoolExecutor(n) as pool, root.open("a") as f:
            if f.tell() == 0:
                print(encode(src), file=f)
            for r in pool.map(collect, jobs[len(prev) :]):
                prev.append(r)
                print(encode(r), file=f, flush=True)
                if len(prev) % 512 == 0:
                    print(len(prev), flush=True)
        root.replace(BANK)
    if len(prev) != len(jobs):
        raise ValueError("count")
    return prev


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    read(int(sys.argv[1]))
