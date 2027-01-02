"""Post hoc factorial check. Reuse the parent entry and swap just one tower."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import g131_entry as entry
from g26_eval import encode
from g65_panel import paired
from v8_collect import digest

settings = entry.play.settings
KEYS = ("parent", "build_only", "combat_only", "mixed")


def swap(key, h, s, audit):
    if key not in KEYS:
        raise ValueError("unknown arm")
    build = "mixed" if key in ("build_only", "mixed") else "parent"
    combat = "mixed" if key in ("combat_only", "mixed") else "parent"
    cmd, env = settings(build, h, s, audit)
    other, env2 = settings(combat, h, s, audit)
    if (
        cmd[0] != other[0]
        or cmd[3:-1] != other[3:-1]
        or cmd[-1] != cmd[1]
        or cmd[2].name != "combat.e2ew"
        or other[2].name != "combat.e2ew"
        or digest(Path(env["SPIRE_RELATION"])) != digest(Path(env2["SPIRE_RELATION"]))
        or (env | {"SPIRE_RELATION": env2["SPIRE_RELATION"]}) != env2
    ):
        raise ValueError("unmatched engine")
    cmd[2] = other[2]
    return cmd, env


def one(job):
    (h, s), sha = job
    p = entry.ROOT / f"{h}-{s}.json"
    if digest(p) != sha:
        raise ValueError("changed comparison")
    items = json.loads(p.read_text())["items"]
    cmd, env = settings("parent", h, s, False)
    env.update(SPIRE_TRAIL54="1", SPIRE_STREAM="131010000")
    t = entry.extract(json.loads(entry.execute(cmd, env).stdout), h, s)
    original = entry.src.read(entry.src.entry(("hold", h, s)))["menus"]["combat"]
    if not t or original["cut"][: len(t["cut"])] != t["cut"]:
        raise ValueError("entry")
    with patch.object(entry.play, "settings", swap):
        for k in KEYS[1:3]:
            items[k] = [entry.run(k, h, s, t, i) for i in range(entry.REPS)]
        if s % 20 == 0:
            for k in ("parent", "mixed"):
                if entry.run(k, h, s, t, 0) != items[k][0]:
                    raise ValueError("diagonal mismatch")
    return h, {k: items[k] for k in KEYS}


def summarize(items):
    out = {}
    for m in items[0]["parent"][0]:
        rows = [[fmean(v[m] for v in r[k]) for k in KEYS] for r in items]
        out[m] = {
            "means": {
                k: fmean(v) for k, v in zip(KEYS, zip(*rows, strict=True), strict=True)
            },
            "build": paired([(b - a + d - c) / 2 for a, b, c, d in rows]),
            "combat": paired([(c - a + d - b) / 2 for a, b, c, d in rows]),
            "interaction": paired([a + d - b - c for a, b, c, d in rows]),
        }
    return out


def main(n):
    base = Path("results/graph131-entry.json")
    raw = json.loads(base.read_text())
    if raw["source"] != entry.origin() or raw["reps"] != entry.REPS:
        raise ValueError("changed sources")
    jobs = list(zip(entry.starts(), raw["hashes"], strict=True))
    cohorts = defaultdict(list)
    with ProcessPoolExecutor(n) as pool:
        for h, row in pool.map(one, jobs):
            cohorts[h].append(row)
    doc = {"source": {str(base): digest(base), "g131_swap.py": digest(Path(__file__))}}
    for h in entry.HEROES:
        g = summarize(cohorts[h])
        if len(cohorts[h]) != raw[h]["entries"] or any(
            g[m]["means"][k] != r["mean"][k]
            for m, r in raw[h]["metrics"].items()
            for k in ("parent", "mixed")
        ):
            raise ValueError("mismatched baseline")
        print(h, g["clears"], flush=True)
        doc[h] = g
    Path("results/graph131-swap.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
