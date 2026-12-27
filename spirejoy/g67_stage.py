"""Exploratory first-stage checks after observing the base test, no model selection."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g57_uid import install

if __name__ in ("__main__", "__mp_main__"):
    install()
from g26_eval import HEROES, STREAM, encode, identity
from g28_eval import contrast
from g65_play import Actor, configured
from g67_eval import read, replay
from g67_play import BASE, TEST
from v8_collect import digest

FOLDERS = {
    "prior": Path("runs/g66/full/step64"),
    **{k: BASE / k / "step64" for k in ("full", "free", "joint")},
}
KEYS = {k: Actor(k) for k in FOLDERS}
METRICS = ("act1", "act2", "won", "complete_j", "skip_fraction")


def settings(k, h, s):
    return configured(FOLDERS[k], h, s, STREAM, "one", "unit", 1, True)


def one(job):
    k, h, s = job
    x = replay(job, settings, KEYS)
    if x["cap"] and replay(job, settings, KEYS) != x:
        raise ValueError("non-repeatable cap")
    skips = sum(o[a][0] == 18 for _, _, o, a, _ in x["picks"])
    return {
        "arm": k,
        "hero": h,
        "opening": s,
        "menus": len(x["picks"]),
        "skips": skips,
        **{key: x[key] for key in METRICS},
    }


def main(n):
    out = {
        "code": digest(Path(__file__)),
        "weights": {k: identity(f) for k, f in FOLDERS.items()},
    }
    for k, f in FOLDERS.items():
        if (
            json.loads((f.parent / "train.jsonl").read_text().splitlines()[64])[
                "source"
            ]
            != out["weights"][k]
        ):
            raise ValueError("wrong snapshot")
    data = {"full": read("base")}
    with ProcessPoolExecutor(n) as pool:
        for k in ("prior", "free", "joint"):
            jobs = [(k, h, s) for s in TEST for h in HEROES]
            rs = list(pool.map(one, jobs))
            if [(r["arm"], r["hero"], r["opening"]) for r in rs] != jobs:
                raise ValueError("wrong order")
            data[k] = {h: [r for r in rs if r["hero"] == h] for h in HEROES}
            print(k, [sum(r["act1"] for r in data[k][h]) for h in HEROES], flush=True)
    for h in HEROES:
        for r in data["full"][h]:
            r.update(
                menus=len(r["picks"]),
                skips=sum(o[a][0] == 18 for _, _, o, a, _ in r["picks"]),
            )
        out[h] = {
            "sums": {
                k: {x: sum(r[x] for r in d[h]) for x in (*METRICS, "skips", "menus")}
                for k, d in data.items()
            },
            "paired": {
                l + "-" + r: contrast(data[l][h], data[r][h], METRICS)
                for l, r in (("free", "prior"), ("full", "free"), ("full", "joint"))
            },
        }
    Path("results/graph67-stage.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
