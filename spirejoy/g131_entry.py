"""Condition on the identical Act 2 entry, then release control for the rest of the run."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import g131_open as src
import g131_play as play
from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g112_bank import extract, start_key
from g122_salt import BIN
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

ROOT = src.BASE / "entries"
ARMS = ("parent", "dense", *play.NEW, "mixed_net")
REPS = 2


def starts():
    index = json.loads(src.mark("hold").read_text())
    if index["source"] != src.source():
        raise ValueError("changed parent")
    for job, sha in zip(src.jobs("hold"), index["hashes"], strict=True):
        p = src.entry(job)
        if digest(p) != sha:
            raise ValueError("changed opening")
        if src.read(p)["entered"]:
            yield job[1:]


def origin():
    return {
        "actors": {k: play.stamp(k) for k in ARMS},
        "files": {
            str(p): digest(Path(p))
            for p in (
                "g131_entry.py",
                "g112_bank.py",
                "g65_panel.py",
                "joyrm/settled30.py",
                "g122_salt.py",
                BIN,
                src.mark("hold"),
            )
        },
    }


def run(k, h, s, t, i):
    cmd, env = play.settings(k, h, s, False)
    cmd[0] = BIN
    stream = 131620000 + i
    env.update(
        SPIRE_PREFIX62=encode(t["cut"]),
        SPIRE_STREAM=str(stream),
        SPIRE_SAMPLE122=str(1000000007 * stream + s),
        SPIRE_TRAIL54="1",
    )
    g = json.loads(execute(cmd, env).stdout)
    j = len(t["cut"])
    bs = g["bosses"]
    fights = [bs[str(b)] for b in range(t["first"], len(bs)) if bs[str(b)]["act"] == 2]
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"] != j
        or g["trace54"][:j] != t["cut"]
        or g["end"] != len(g["trace54"])
        or start_key(fights[0]) != t["key"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("mismatched second act")
    values = [scalar(credit(b, limit=window(b, True))[0]) for b in fights]
    clears = sum(b["cleared"] for b in fights)
    return {
        "first": int(fights[0]["cleared"]),
        "three": int(clears >= 3),
        "clears": clears,
        "boss": int(any(b["room"] == "boss" for b in fights)),
        "pass": int(any(b["room"] == "boss" and b["cleared"] for b in fights)),
        "win": int(g["won"]),
        "joy": fmean(values),
        "cap": int("cap" in g),
    }


def one(job):
    h, s = job
    p = ROOT / f"{h}-{s}.json"
    if not p.exists():
        c, e = play.settings("parent", h, s, False)
        e.update(SPIRE_TRAIL54="1", SPIRE_STREAM="131010000")
        t = extract(json.loads(execute(c, e).stdout), h, s)
        m = src.read(src.entry(("hold", h, s)))["menus"]["combat"]
        if not t or m["cut"][: len(t["cut"])] != t["cut"]:
            raise ValueError("entry mismatch")
        d = {k: [run(k, h, s, t, i) for i in range(REPS)] for k in ARMS}
        p.with_suffix(".tmp").write_text(encode({"job": job, "items": d}))
        p.with_suffix(".tmp").replace(p)
    out = json.loads(p.read_text())
    if tuple(out["job"]) != job or any(len(out["items"][k]) != REPS for k in ARMS):
        raise ValueError("partial")
    return out["items"], digest(p)


def report(n):
    start = origin()
    src.guard(ROOT, start)
    stats = defaultdict(list)
    hashes = []
    with ProcessPoolExecutor(n) as pool:
        jobs = list(starts())
        for (h, s), (row, sha) in zip(jobs, pool.map(one, jobs), strict=True):
            stats[h].append(row)
            hashes.append(sha)
            if len(hashes) % 20 == 0:
                print(len(hashes), len(jobs), flush=True)
    if start != origin():
        raise ValueError("drift")
    out = {"source": start, "reps": REPS, "hashes": hashes}
    for h in HEROES:
        items = stats[h]
        agg = {}
        for metric in items[0]["parent"][0]:
            means = {k: [fmean(x[metric] for x in r[k]) for r in items] for k in ARMS}
            agg[metric] = {
                "mean": {k: fmean(x) for k, x in means.items()},
                "paired": {
                    a + "-" + b: paired(
                        [x - y for x, y in zip(means[a], means[b], strict=True)]
                    )
                    for a, b in play.PAIRS
                    if a in ARMS and b in ARMS
                },
            }
        out[h] = {"entries": len(items), "metrics": agg}
        print(h, agg["clears"]["mean"], flush=True)
    Path("results/graph131-entry.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report(int(sys.argv[1]))
