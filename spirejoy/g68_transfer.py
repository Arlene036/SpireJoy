"""Separate the effects of tuning build vs combat under fixed lookahead.

Each swapped tower includes its own copy of the shared first block.
These are diagnostic policies only. Never choose a checkpoint on this panel.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from g57_uid import install

if __name__ in ("__main__", "__mp_main__"):
    install()

from g26_eval import HEROES, encode
from g65_panel import paired
from g67_eval import replay
from g68_eval import read
from g68_play import ARMS, BASE, TEST, settings, stamp
from v8_collect import digest

STAGES = ("base", "full")
FIELDS = (
    "act1",
    "act2",
    "won",
    "high",
    "met_boss",
    "floor",
    "complete_j",
    "skip_fraction",
    "size",
    "cap",
)


def configure(key, h, s):
    b, c = key.split("-")
    a, x = settings(b, h, s)
    y, z = settings(c, h, s)
    for k in ("SPIRE_BLIND51", "SPIRE_EXTRA54", "SPIRE_FAMILIES60", "SPIRE_STREAM"):
        if x.get(k) != z.get(k):
            raise ValueError(k)
    a[2] = y[2]
    if a[1] != a[-1]:
        raise ValueError("different draft and build snapshots")
    return a, x


def one(job):
    r = replay(job, configure, ARMS)
    return {k: r[k] for k in (*FIELDS, "opening", "hero", "trace54")}


def difference(a, b):
    delta = [float(x["act1"]) - y["act1"] for x, y in zip(a, b, strict=True)]
    return {
        "gain": delta.count(1.0),
        "loss": delta.count(-1.0),
        "act1": paired(delta),
        "joy": paired(
            [x["complete_j"] - y["complete_j"] for x, y in zip(a, b, strict=True)]
        ),
    }


def main(n):
    manifest = {"actors": {k: stamp(k) for k in STAGES}, "code": digest(Path(__file__))}
    data = {(k, k): read(k) for k in STAGES}
    out = {"source": manifest, "diagonal": 0, "heroes": {}}
    with ProcessPoolExecutor(n) as pool:
        for k in STAGES:
            for h in HEROES:
                for row in data[k, k][h][:3]:
                    example = pool.submit(
                        one, (k + "-" + k, h, row["opening"])
                    ).result()
                    if any(example[t] != row[t] for t in example):
                        raise ValueError("diagonal replay mismatch")
                    out["diagonal"] += 1
        for b, c in (STAGES, STAGES[::-1]):
            key = b + "-" + c
            tasks = [(key, h, s) for s in TEST for h in HEROES]
            path = BASE / f"swap-{key}.jsonl"
            if not path.exists():
                path.write_text(encode(manifest) + "\n")
            with path.open() as f:
                if json.loads(next(f)) != manifest:
                    raise ValueError("source drift")
                rows = list(map(json.loads, f))
            with path.open("a") as f:
                for r in pool.map(one, tasks[len(rows) :]):
                    print(encode(r), file=f, flush=True)
                    rows.append(r)
            if [(key, r["hero"], r["opening"]) for r in rows] != tasks:
                raise ValueError("order mismatch")
            data[b, c] = {h: [r for r in rows if r["hero"] == h] for h in HEROES}
            print(
                key, [sum(r["act1"] for r in data[b, c][h]) for h in HEROES], flush=True
            )
            out[key] = digest(path)
    for h in HEROES:
        item = out["heroes"][h] = {"groups": {}}
        for (b, c), both in data.items():
            item["groups"][b + "-" + c] = {
                k: (
                    mean(r[k] for r in both[h])
                    if k in ("floor", "complete_j", "skip_fraction", "size")
                    else sum(r[k] for r in both[h])
                )
                for k in FIELDS
            }
        for k in STAGES:
            item["build_at_" + k] = difference(data["full", k][h], data["base", k][h])
            item["combat_at_" + k] = difference(data[k, "full"][h], data[k, "base"][h])
    Path("results/graph68-transfer.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
