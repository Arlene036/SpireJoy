"""Stress-test access to real W on deduplicated in-training winning prefixes.

Use fresh policy RNG. The openings were used for training and cannot be held out.
Aggregate options within each suffix separately from the policy's expected win.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g74_collect import collect
from g74_play import ARMS, BASE, PRE, folder, stamp
from v8_collect import digest

ACTORS = ("base", "full", "late")
START = 74160001
REPS = 16


def prefixes(plan, h):
    out = {}
    for i, rows in enumerate(plan[PRE:]):
        if i % 4 != 3:
            continue
        ((s, cut),) = [
            (s, cut)
            for hero, s, k, cut, dtype in rows
            if hero == h and k == "late" and dtype == "10"
        ]
        key = encode([s, cut])
        if key not in out:
            out[key] = (s, cut)
    return list(out.values())


def one(job):
    k, h, s, cut, u = job
    arg = (folder(ARMS[k]), h, s, u, cut, "10", "late", "split", "unit")
    meta, _ = collect(arg)
    r = meta["outcomes"]
    if r["at"] != len(cut) or r["act"] != 3:
        raise ValueError("missed final menu")
    y = np.array(r["values"]).reshape(2, -1, 6)
    return {
        "wins": y[:, :, 0].tolist(),
        "joy": y[:, :, 1].tolist(),
        "scores": r["scores"],
        "kinds": r["kinds"],
        "caps": meta["branch_cap"],
    }


def summarize(rows):
    z = np.array(rows[0]["scores"])
    if not all(
        r["kinds"] == rows[0]["kinds"]
        and np.allclose(z, r["scores"], atol=1e-5, rtol=0)
        for r in rows
    ):
        raise ValueError("menu changed")
    p = np.exp(z - z.max())
    p /= p.sum()
    wins = np.concatenate([r["wins"] for r in rows])
    j = np.concatenate([r["joy"] for r in rows])
    return {
        "wins": int(wins.sum()),
        "trials": wins.size,
        "streams": len(wins),
        "actions": len(p),
        "varies": int((np.ptp(wins, axis=1) > 0).sum()),
        "caps": sum(r["caps"] for r in rows),
        "weighted_w": float(wins.mean(0) @ p),
        "weighted_j": float(j.mean(0) @ p),
        "wins_by_slot": wins.sum(0).astype(int).tolist(),
    }


def main(n):
    f = BASE / "late-plan.json"
    plan = json.loads(f.read_text())
    out = {
        "code": digest(Path(__file__)),
        "curriculum": digest(f),
        "actors": {k: stamp(k) for k in ACTORS},
        "heroes": {},
    }
    with ProcessPoolExecutor(n) as pool:
        for h in HEROES:
            paths = prefixes(plan, h)
            if len({s for s, _ in paths}) != 1:
                raise ValueError("unexpected source")
            out["heroes"][h] = []
            for j, (s, cut) in enumerate(paths):
                group = {}
                for k in ACTORS:
                    data = list(
                        pool.map(
                            one,
                            [(k, h, s, cut, START + j * 100 + u) for u in range(REPS)],
                        )
                    )
                    group[k] = summarize(data)
                print(
                    h,
                    j,
                    [
                        (k, m["wins"], m["trials"], m["varies"])
                        for k, m in group.items()
                    ],
                    flush=True,
                )
                out["heroes"][h].append(group)
    Path("results/graph74-near.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
