"""Expand reached failure frontiers. Resume only for training, never for a win claim."""

import json
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g122_entries as boss
import g124_entries as middle
import g125_play as parent
from g26_eval import encode
from g53_screen import execute
from g112_bank import start_key
from g122_salt import BIN
from v8_collect import digest

BASE = Path("runs/g126")
ROOT = BASE / "trials"
MARK = ROOT / "complete.json"
REPS = 4
DEPTH = 5
STREAM = 126000000
TEST = [s + i for s in (305100000, 305300000, 305500000, 305700000) for i in range(250)]
SOURCES = (middle, boss)


def entries(part):
    result = []
    for module in SOURCES:
        for t in module.load(part):
            result.append(
                {
                    k: t[k]
                    for k in ("hero", "opening", "cut", "first", "key", "room", "floor")
                }
                | {"act": 2}
            )
    if len({(r["hero"], r["opening"]) for r in result}) != len(result):
        raise ValueError("overlapping starts")
    return result


def locks():
    tr, te = ({t["opening"] for t in entries(k)} for k in ("train", "hold"))
    if tr & te or (tr | te | set(parent.TEST)) & set(TEST) or len(set(TEST)) != 1000:
        raise ValueError("test overlap")
    ancestor = parent.stamp("joint")
    if (
        ancestor
        != json.loads(Path("results/graph125.json").read_text())["locks"]["joint"]
    ):
        raise ValueError("unverified parent")
    return {
        "parent": ancestor,
        "source": {
            str(p): digest(p)
            for p in (
                BIN,
                Path("g126_collect.py"),
                Path("GRAPH126_PLAN.md"),
                *(m.file("train") for m in SOURCES),
            )
        },
    }


def stem(t, d, i):
    return ROOT / f"{t['hero']}-{t['opening']}-{d}-{i}.bin"


def load(path):
    x = json.loads(zlib.decompress(path.with_suffix(".z").read_bytes()))
    if digest(path) != x["data"]:
        raise ValueError("bad trace")
    return x


def rollout(t, u, settings, k, dst=None):
    c, e = settings(k, t["hero"], t["opening"], False)
    c[0] = BIN
    if dst is not None:
        c[5:7] = ["trace-cal", dst]
    cut = t["cut"]
    e.update(
        SPIRE_PREFIX62=encode(cut),
        SPIRE_SAMPLE122=str(1000000007 * u + t["opening"]),
        SPIRE_STREAM=str(u),
        SPIRE_TRAIL54="1",
    )
    g = json.loads(execute(c, e).stdout)
    first = g["bosses"][str(t["first"])]
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or g["end"] != len(g["trace54"])
        or start_key(first) != t["key"]
        or first["act"] != t["act"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("inexact branch start")
    return g


def future(t, g):
    if g["won"] or "cap" in g:
        return None
    last = len(g["bosses"]) - 1
    b = g["bosses"][str(last)]
    if last <= t["first"] or b["cleared"]:
        return None
    for j, a, f, i, room in g["gates54"]:
        if i != last or not room or j >= g["end"] or g["trace54"][j][0] not in (1, 2):
            continue
        if a != b["act"] or room != b["room"] or j <= len(t["cut"]):
            raise ValueError("wrong frontier")
        return {
            "hero": t["hero"],
            "opening": t["opening"],
            "act": a,
            "room": room,
            "floor": f,
            "cut": g["trace54"][:j],
            "first": last,
            "key": start_key(b),
        }
    return None


def branch(t, d, i):
    path = stem(t, d, i)
    meta = path.with_suffix(".z")
    if not meta.exists():
        g = rollout(t, STREAM + d * REPS + i, parent.settings, "joint", path)
        x = {
            "origin": t,
            "future": future(t, g),
            "won": g["won"],
            "cap": g.get("cap"),
            "events": g["bosses"],
            "prefix": g["trace54"],
            "combat": [[p[0], p[1], p[5]] for p in g["probes51"]],
            "draft": [[r[0], r[4]] for r in g["kg"]],
            "data": digest(path),
            "trial": [d, i],
        }
        tmp = meta.with_suffix(".tmp")
        tmp.write_bytes(zlib.compress(encode(x).encode(), 1))
        tmp.replace(meta)
    x = load(path)
    if x["origin"] != t or x["trial"] != [d, i]:
        raise ValueError("stale input")
    return x, digest(meta)


def advance(group):
    nxt = [x["future"] for x in group if x["future"] is not None]
    return max(nxt, key=lambda t: t["first"], default=None)


def verified():
    info = json.loads(MARK.read_text())
    if info["origin"] != locks():
        raise ValueError("source mismatch")
    starts = entries("train")
    for d, checks in enumerate(info["hashes"]):
        later = []
        for t, codes in zip(starts, checks, strict=True):
            group = []
            for i, v in zip(range(REPS), codes, strict=True):
                path = stem(t, d, i)
                if v != digest(path.with_suffix(".z")):
                    raise ValueError("modified episode")
                x = load(path)
                if x["origin"] != t or x["trial"] != [d, i]:
                    raise ValueError("unpaired trial")
                group.append(x)
            yield d, t, group
            if nxt := advance(group):
                later.append(nxt)
        starts = later
    if len(info["hashes"]) != DEPTH and starts:
        raise ValueError("missing level")


def expand(todo, n):
    origin = locks()
    hashes = []
    ROOT.mkdir(parents=True, exist_ok=True)
    mark = ROOT / "origin.json"
    if mark.exists() and json.loads(mark.read_text()) != origin:
        raise ValueError("different origin")
    mark.write_text(encode(origin))
    with ThreadPoolExecutor(n) as pool:
        for d in range(DEPTH):
            if not todo:
                break
            q = [[pool.submit(branch, t, d, i) for i in range(REPS)] for t in todo]
            checks = []
            later = []
            wins = caps = 0
            for j, u in enumerate(q):
                group, codes = zip(*(f.result() for f in u), strict=True)
                checks.append(codes)
                wins += sum(int(x["won"]) for x in group)
                caps += sum(x["cap"] is not None for x in group)
                if nxt := advance(group):
                    later.append(nxt)
                if j % 64 == 0:
                    print("depth", d, "entries", j + 1, "of", len(todo), flush=True)
            print(
                d, len(todo), len(later), "resumed wins", wins, "caps", caps, flush=True
            )
            hashes.append(checks)
            todo = later
    if locks() != origin:
        raise ValueError("changed protocol")
    MARK.write_text(encode({"origin": origin, "hashes": hashes}))


if __name__ == "__main__":
    expand(entries("train"), int(sys.argv[1]))
