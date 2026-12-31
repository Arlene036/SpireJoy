"""Reserve new natural prefixes independent from curriculum, training and final tests."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from unittest.mock import patch

import g98_bank as storage
import g100_bank as bank
from g26_eval import HEROES, encode
from g53_screen import execute
from g99_bank import positions as drafts
from g100_play import BASE, TEST
from v8_collect import digest

FOLDER = BASE / "fresh"
INDEX = BASE / "fresh.jsonl"
PREFIX = BASE / "entrances.jsonl"
BEGIN = 246100000
COUNT = 32


def choose(job):
    h, s, a = job
    c, e = bank.settings("cold", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM=str(102100001 + s - BEGIN))
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"] or g["end"] != len(g["trace54"]):
        raise ValueError("not fresh")
    r = {"actions": g["trace54"], "gates": g["gates54"]}
    # Draw target positions independently of future length. Only condition on
    # arriving at that decision, with no subsequent success requirement.
    rng = Random(s)
    out = []
    for t, positions, stop in ((1, storage.positions, 20), (10, drafts, 3)):
        target = rng.randrange(stop)
        candidates = positions(r, a)
        if len(candidates) > target:
            out.append(["fresh", h, s, a, t, r["actions"][: candidates[target]]])
    return out


def path(job):
    return FOLDER / bank.path(job).name


def jobs():
    paths = list(map(json.loads, PREFIX.read_text().splitlines()))
    seen = set()
    for h in HEROES:
        for a in (1, 2):
            for t in (1, 10):
                group = [v[2] for v in paths if (v[1], v[3], v[4]) == (h, a, t)]
                if len(set(group)) != COUNT or len(group) != COUNT:
                    raise ValueError("unbalanced validation")
                seen.update(group)
    if len(paths) != COUNT * 8 or set(TEST) & seen or min(seen) < BEGIN:
        raise ValueError("invalid validation")
    return paths


def lock():
    return {
        "generator": digest(Path(__file__)),
        "bank": bank.lock(),
        "prefixes": digest(PREFIX),
    }


def generate(n):
    if PREFIX.exists():
        return
    tmp = PREFIX.with_suffix(".partial")
    with ThreadPoolExecutor(n) as pool, tmp.open("w") as f:
        for j, h in enumerate(HEROES):
            for a in (1, 2):
                count = {1: 0, 10: 0}
                start = BEGIN + 10000 * (2 * j + a)
                for i in range(0, 10000, 32):
                    for group in pool.map(
                        choose, [(h, start + i + v, a) for v in range(32)]
                    ):
                        for v in group:
                            if count[v[4]] < COUNT:
                                print(encode(v), file=f)
                                count[v[4]] += 1
                    if min(count.values()) == COUNT:
                        print(h, a, i + 32, flush=True)
                        break
                else:
                    raise ValueError("insufficient coverage")
    tmp.replace(PREFIX)


def collect(job):
    with patch.object(bank, "FOLDER", FOLDER):
        return bank.collect(job)


def load(workers=0):
    with patch.multiple(
        storage,
        FOLDER=FOLDER,
        INDEX=INDEX,
        jobs=jobs,
        path=path,
        lock=lock,
        collect=collect,
    ):
        return storage.load(None if workers else "fresh", None, workers)


if __name__ == "__main__":
    n = int(sys.argv[1])
    generate(n)
    load(n)
