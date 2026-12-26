"""Branch at third-act entry and each boss start. Deduplicate action prefixes."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from g26_eval import encode
from g54_roll import BASE, START, TRAIN, lock, read, record, run
from v8_collect import digest


def limits():
    return {
        "source": lock(),
        "parent": digest(BASE / "seconds.json"),
        "code": digest(Path(__file__)),
    }


def key(g, i):
    return sha256(
        encode(
            [
                g["trace54"][:i],
                g["trace54"][i][::2],
                [x for x in g["gates54"] if x[0] <= i],
            ]
        ).encode()
    ).hexdigest()


def index(r, level):
    if level == 0:
        return r[6]
    return r[7][level - 1] if len(r[7]) >= level else None


def rebuild(job):
    h, s, plan, expected, level = job
    g = run(h, s, plan)
    if record(g) != expected:
        raise ValueError("reproduction failed")
    idx = index(expected, level)
    return [h, s, plan, expected, idx, key(g, idx)]


def attempt(job):
    h, s, plan, idx, proof, stream, weight = job
    active = [*plan, [idx, stream, weight]]
    g = run(h, s, active)
    if key(g, idx) != proof:
        raise ValueError("checkpoint changed")
    return [h, s, active, record(g)]


def train_rows():
    return [
        [h, s, [[ix, r, w]], v]
        for h, s, ix, rows in read()
        if s < START + TRAIN
        for r, w, v in rows
        if v[6] is not None and not v[4]
    ]


def collect(n):
    src = limits()
    collected = train_rows()
    with ProcessPoolExecutor(n) as pool:
        for level, count in enumerate([6, 4, 6]):
            work = [
                (*x, level)
                for x in collected
                if index(x[3], level) is not None and not x[3][4]
            ]
            found = {}
            for h, s, plan, v, i, proof in pool.map(rebuild, work):
                found.setdefault((h, s, proof), (plan, v, i))
            jobs = [
                (h, s, plan, i, proof, 100 * (1 + level) + j, w)
                for (h, s, proof), (plan, _, i) in found.items()
                for j in range(count)
                for w in (0, 50)
            ]
            print("stage", level, len(found), len(jobs), flush=True)
            add = []
            for row in pool.map(attempt, jobs):
                add.append(row)
                if len(add) % 64 == 0:
                    print(
                        level,
                        len(add),
                        sum(len(a[3][7]) >= 1 for a in add),
                        sum(len(a[3][7]) >= 2 for a in add),
                        sum(a[3][1] for a in add),
                        flush=True,
                    )
            meta = {
                "source": src,
                "level": level,
                "states": [
                    [h, s, proof, plan, v, i]
                    for (h, s, proof), (plan, v, i) in found.items()
                ],
                "tries": add,
            }
            (BASE / f"late{level}.json").write_text(encode(meta))
            print("completed", level, len(add), sum(a[3][1] for a in add), flush=True)
            collected += add


def level_data(level):
    data = json.loads((BASE / f"late{level}.json").read_text())
    if data["source"] != limits():
        raise ValueError("changed data")
    return data


if __name__ == "__main__":
    collect(int(sys.argv[1]))
