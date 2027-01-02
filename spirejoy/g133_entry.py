"""Hold out full openings. Condition all post-entry comparisons on the same histories."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

import g131_entry as prior
import g133_play as play
from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g112_bank import extract
from v8_collect import digest

ROOT = play.BASE / "entries"
ARMS = ("parent", *play.NAMES, "guard_net", "branch_net", "fixed_net")
REPS = prior.REPS
INDEX = ROOT / "origins.json"


def origins():
    return {
        "parent": play.stamp("parent"),
        "files": {
            str(p): digest(Path(p))
            for p in (
                "g133_entry.py",
                "g131_entry.py",
                "g112_bank.py",
                "g65_panel.py",
                prior.BIN,
                "joyrm/settled30.py",
            )
        },
    }


def capture(job):
    h, s = job
    c, e = play.settings("parent", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM="133010000")
    return extract(json.loads(execute(c, e).stdout), h, s)


def prepare(n):
    ROOT.mkdir(exist_ok=True, parents=True)
    start = origins()
    with ProcessPoolExecutor(n) as pool:
        rows = list(pool.map(capture, [(h, s) for h in HEROES for s in play.HOLD]))
    items = [r for r in rows if r is not None]
    doc = {"inputs": start, "items": items}
    if origins() != start or (INDEX.exists() and json.loads(INDEX.read_text()) != doc):
        raise ValueError("changed opportunities")
    INDEX.write_text(encode(doc))
    for h in HEROES:
        print(h, len(play.HOLD), sum(t["hero"] == h for t in items), flush=True)


def origin():
    return {
        "actors": {k: play.stamp(k) for k in ARMS},
        "files": origins()["files"] | {str(INDEX): digest(INDEX)},
    }


def one(t):
    h, s = t["hero"], t["opening"]
    p = ROOT / f"{h}-{s}.json"
    if not p.exists():
        with patch.object(prior, "play", play):
            d = {k: [prior.run(k, h, s, t, i) for i in range(REPS)] for k in ARMS}
        p.with_suffix(".tmp").write_text(encode({"job": [h, s], "items": d}))
        p.with_suffix(".tmp").replace(p)
    obj = json.loads(p.read_text())
    d = obj["items"]
    if (
        obj["job"] != [h, s]
        or sorted(d) != sorted(ARMS)
        or any(len(row) != REPS for row in d.values())
    ):
        raise ValueError("unpaired history")
    return h, d, digest(p)


def report(n):
    src = json.loads(INDEX.read_text())
    if src["inputs"] != origins():
        raise ValueError("input mismatch")
    start = origin()
    prior.src.guard(ROOT, start)
    groups = defaultdict(list)
    out = {"source": start, "hashes": [], "reps": REPS}
    with ProcessPoolExecutor(n) as pool:
        for h, rows, sha in pool.map(one, src["items"]):
            groups[h].append(rows)
            out["hashes"].append(sha)
            if len(out["hashes"]) % 40 == 0:
                print(len(out["hashes"]), len(src["items"]), flush=True)
    for h in HEROES:
        agg = {}
        for metric in groups[h][0]["parent"][0]:
            vals = {
                k: [fmean(x[metric] for x in r[k]) for r in groups[h]] for k in ARMS
            }
            agg[metric] = {
                "mean": {k: fmean(v) for k, v in vals.items()},
                "paired": {
                    a + "-" + b: paired(
                        [x - y for x, y in zip(vals[a], vals[b], strict=True)]
                    )
                    for a, b in play.PAIRS
                    if a in vals and b in vals
                },
            }
        out[h] = {"entries": len(groups[h]), "metrics": agg}
        print(h, agg["clears"]["mean"], flush=True)
    if origin() != start:
        raise ValueError("drift")
    Path("results/graph133-entry.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    (prepare if "prepare" in sys.argv else report)(int(sys.argv[1]))
