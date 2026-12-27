"""Paired from-floor-one evaluation. No training restarts allowed."""

import json
import sys

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()
from concurrent.futures import ProcessPoolExecutor

from g26_eval import HEROES, encode
from g67_eval import replay as evaluate
from g77_play import ARMS, BASE, TEST
from g77_runtime import settings, stamp


def replay(job):
    return evaluate(job, settings, ARMS)


def jobs(key):
    return [(key, h, s) for s in TEST for h in HEROES]


def file(key):
    return BASE / (key + ".jsonl")


def records(key, p, partial=False):
    with p.open() as f:
        if json.loads(next(f)) != stamp(key):
            raise ValueError("changed settings")
        data = list(map(json.loads, f))
    todo = jobs(key)
    if partial:
        todo = todo[: len(data)]
    if [(key, r["hero"], r["opening"]) for r in data] != todo:
        raise ValueError("different openings")
    return data


def read(key):
    a = records(key, file(key))
    return {h: [r for r in a if r["hero"] == h] for h in HEROES}


def play(key, n):
    if file(key).exists():
        read(key)
        return
    tmp = file(key).with_suffix(".partial")
    prev = records(key, tmp, True) if tmp.exists() else []
    with ProcessPoolExecutor(n) as pool, tmp.open("a") as f:
        if not prev and not f.tell():
            print(encode(stamp(key)), file=f)
        for i, v in enumerate(pool.map(replay, jobs(key)[len(prev) :]), len(prev) + 1):
            if v["cap"] and replay((key, v["hero"], v["opening"])) != v:
                raise ValueError("unverified cap")
            print(encode(v), file=f, flush=True)
            if i % 500 == 0:
                print(key, i, flush=True)
    data = records(key, tmp)
    tmp.replace(file(key))
    print(
        key,
        [
            (
                sum(x["act1"] for x in a),
                sum(x["act2"] for x in a),
                sum(x["won"] for x in a),
            )
            for a in (data[::2], data[1::2])
        ],
        flush=True,
    )


if __name__ == "__main__":
    for k in sys.argv[2:]:
        play(k, int(sys.argv[1]))
