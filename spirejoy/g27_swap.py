"""Post hoc tower swap on the graph panel, with the direct graph readout off."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from statistics import mean

from g26_eval import HEROES, encode, identity
from g27_cross import BLOCK, crossed, read
from g27_eval import POLICIES, contrast, lock, replay
from g27_rollout import OUT
from g27_summary import METRICS
from v8_collect import digest

SWAPS = {"build_only": ("strong", "blind"), "combat_only": ("blind", "strong")}


def prepare(k):
    build, combat = SWAPS[k]
    p = OUT / k
    p.mkdir(exist_ok=True)
    for name, origin in (
        ("build.e2ew", build),
        ("combat.e2ew", combat),
        ("edges.json", build),
    ):
        src = crossed(origin, False) / name
        if not (p / name).exists():
            copyfile(src, p / name)
        if digest(p / name) != digest(src):
            raise ValueError("swapped weights mismatch")
    if identity(p)["edges"] != identity(crossed("blind", False))["edges"]:
        raise ValueError("graph not disabled")
    POLICIES[k] = p
    return lock(k) | {"swap": digest(Path(__file__))}


def simulate(k):
    path = OUT / f"{k}.jsonl"
    tmp = path.with_suffix(".tmp")
    header = prepare(k)
    with ThreadPoolExecutor(4) as pool, tmp.open("x") as f:
        print(encode(header), file=f)
        for i, r in enumerate(
            pool.map(replay, [(k, h, s) for s in BLOCK for h in HEROES]), 1
        ):
            print(encode(r), file=f)
            if i % 500 == 0:
                print(k, i, flush=True)
    tmp.replace(path)


def summary():
    data = {k: read(k, False) for k in ("strong", "blind")}
    for k in SWAPS:
        with (OUT / f"{k}.jsonl").open() as f:
            if json.loads(next(f)) != prepare(k):
                raise ValueError("stale tower swap")
            rows = list(map(json.loads, f))
        if [(r["opening"], r["hero"]) for r in rows] != [
            (s, h) for s in BLOCK for h in HEROES
        ]:
            raise ValueError("partial panel")
        data[k] = {h: [r for r in rows if r["hero"] == h] for h in HEROES}
    means = {
        k: {h: {m: mean(r[m] for r in d[h]) for m in METRICS} for h in HEROES}
        for k, d in data.items()
    }
    diff = {
        k: {h: contrast(d[h], data["blind"][h], METRICS) for h in HEROES}
        for k, d in data.items()
        if k != "blind"
    }
    output = {
        "means": means,
        "delta_from_blind": diff,
        "locks": {k: prepare(k) for k in SWAPS},
    }
    Path("results/graph27-towers.json").write_text(encode(output) + "\n")
    for k, arms in diff.items():
        print(k, [arms[h]["floor"] for h in HEROES])


if __name__ == "__main__":
    if sys.argv[1] == "report":
        summary()
    else:
        simulate(sys.argv[1])
