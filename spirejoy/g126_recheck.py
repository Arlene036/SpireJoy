"""Positive examples from training only. Test repeatability without reusing action streams."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import encode
from g126_collect import MARK, REPS, ROOT, STREAM, load, rollout
from g126_play import NEW, settings, stamp
from joyrm.sequence125 import evaluate
from v8_collect import digest

OUT = Path("results/graph126-recheck.json")
STREAMS = range(126300001, 126300033)


def winners():
    if not MARK.exists():
        raise ValueError("incomplete bank")
    known = {
        x
        for level in json.loads(MARK.read_text())["hashes"]
        for group in level
        for x in group
    }
    for f in sorted(ROOT.glob("*.z")):
        if digest(f) not in known:
            raise ValueError("unexpected sample")
        x = load(f.with_suffix(".bin"))
        if x["won"]:
            yield x


def repeat(job):
    t, k, u = job
    g = rollout(t, u, settings, k)
    if "cap" in g:
        return Counter(censored=1)
    won = int(g["won"])
    events = g["bosses"]
    return Counter(
        n=1,
        first=int(events[str(t["first"])]["cleared"]),
        act3=int(events[str(len(events) - 1)]["act"] == 3),
        boss3=int(any(b["room"] == "boss" and b["act"] == 3 for b in events.values())),
        won=won,
        high=int(won and evaluate(events, True)["J"] >= 0.7),
    )


def report(n):
    out = {"code": {str(f): digest(f) for f in (Path(__file__), MARK)}, "examples": []}
    with ProcessPoolExecutor(n) as pool:
        for x in winners():
            t = x["origin"]
            d, i = x["trial"]
            g = rollout(t, STREAM + d * REPS + i, settings, "parent")
            if (
                not g["won"]
                or g["bosses"] != x["events"]
                or g["trace54"] != x["prefix"]
            ):
                raise ValueError("failed to reproduce selected success")
            r = {
                "hero": t["hero"],
                "floor": t["floor"],
                "room": t["room"],
                "depth": d,
                "J": evaluate(g["bosses"], True)["J"],
            }
            for k in ("parent", *NEW):
                r[k] = {
                    "weights": stamp(k)["source"],
                    "results": dict(
                        sum(pool.map(repeat, [(t, k, u) for u in STREAMS]), Counter())
                    ),
                }
            out["examples"].append(r)
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report(int(sys.argv[1]))) + "\n")
