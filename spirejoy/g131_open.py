"""Natural Act 2 opportunities, sampled without outcome or named-card filters."""

import json
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import g130_play as old
from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g112_bank import start_key
from g119_bank import context
from g128_data import freeze
from v8_collect import digest
from v9_data import decode

BASE = Path("runs/g131")
SPLITS = {"train": range(314100000, 314101536), "hold": range(314500000, 314500384)}
TEST = [b + i for b in (315100000, 315300000, 315500000, 315700000) for i in range(250)]
TAGS = ("combat", "draft")


def source():
    seeds = [*SPLITS["train"], *SPLITS["hold"], *TEST]
    if len(set(seeds)) != len(seeds) or min(seeds) <= max(old.TEST):
        raise ValueError("overlap")
    return {
        "actor": old.stamp("parent"),
        "inputs": {
            k: digest(Path(k))
            for k in (
                "g131_open.py",
                "GRAPH131_PLAN.md",
                "g130_play.py",
                "g119_bank.py",
                "g112_bank.py",
                "g128_data.py",
                "g55_bank.py",
                "v9_data.py",
            )
        },
    }


def jobs(split):
    return [(split, h, s) for s in SPLITS[split] for h in HEROES]


def entry(job):
    part, h, s = job
    return BASE / "opening" / part / f"{h}-{s}.z"


def mark(split):
    return BASE / "opening" / split / "index.json"


def locate(g, s):
    groups = defaultdict(list)
    for j, i, t, d, a, *_ in g["probes51"]:
        if (
            a == 2
            and d == 1
            and g["bosses"][str(i)]["room"] in ("monster", "elite")
            and g["trace54"][j][2] > 1
        ):
            groups[i].append((j, t))
    if groups:
        rng = Random(s + 131)
        idx = rng.choice(sorted(groups))
        j, t = rng.choice(groups[idx])
        b = g["bosses"][str(idx)]
        yield (
            "combat",
            j,
            idx,
            {
                "room": b["room"],
                "key": start_key(b),
                "turn": t,
                "eligible": len(groups),
                "fight": 1
                + sum(v["act"] == 2 for k, v in g["bosses"].items() if int(k) < idx),
            },
        )
    drafts = [p for p in g["picks"] if p[0] == 2 and len(p[2]) > 1]
    if drafts:
        p = Random(s + 1131).choice(drafts)
        j = p[4]
        yield (
            "draft",
            j,
            offset(g, j, False),
            {"options": p[:3], "eligible": len(drafts)},
        )


def collect(job):
    _, h, s = job
    c, e = old.settings("parent", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM="131010000")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace"
        c[5:7] = ["trace-cal", path]
        g = json.loads(execute(c, e).stdout)
        if (
            g["retry"]
            or g["practice"]
            or g["restart62"]
            or g["end"] != len(g["trace54"])
        ):
            raise ValueError("unexpected restart")
        doc = {
            "job": job,
            "entered": any(b["act"] == 2 for b in g["bosses"].values()),
            "cap": "cap" in g,
            "menus": {},
        }
        picks = {j: (tag, i, m) for tag, j, i, m in locate(g, s)}
        if picks:
            for r in decode(path):
                j = r["index"]
                if j not in picks:
                    continue
                tag, i, m = picks.pop(j)
                if (
                    not r["sample"]
                    or r["dtype"] != (1 if tag == "combat" else 10)
                    or g["trace54"][j] != [r["dtype"], r["a"], r["n_classes"]]
                    or i != offset(g, j, tag == "combat")
                ):
                    raise ValueError("bad target")
                r["edge"], p = context(g, r)
                doc["menus"][tag] = {
                    "row": freeze(r),
                    "prob": p.tolist(),
                    "idx": i,
                    "cut": g["trace54"][:j],
                    **m,
                }
            if picks:
                raise ValueError("lost decisions")
    return doc


def read(path):
    return json.loads(zlib.decompress(path.read_bytes()))


def save(path, d):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(zlib.compress(encode(d).encode(), 1))
    tmp.replace(path)


def one(job):
    path = entry(job)
    if not path.exists():
        save(path, collect(job))
    d = read(path)
    if tuple(d["job"]) != job:
        raise ValueError("incorrect split")
    c = Counter(starts=1, entered=int(d["entered"]), caps=int(d["cap"]))
    for tag, v in d["menus"].items():
        c[tag] += 1
        c[tag + "_options"] += v["row"]["n_classes"]
        if tag == "combat":
            c[v["room"]] += 1
            c["later"] += int(v["fight"] > 1)
    return digest(path), c


def guard(root, origin):
    root.mkdir(parents=True, exist_ok=True)
    p = root / "source.json"
    if p.exists() and json.loads(p.read_text()) != origin:
        raise ValueError("inputs changed")
    p.write_text(encode(origin))


def main(split, n):
    start = source()
    guard(mark(split).parent, start)
    counts = defaultdict(Counter)
    hashes = []
    pooljobs = jobs(split)
    with ProcessPoolExecutor(n) as pool:
        for job, (code, c) in zip(pooljobs, pool.map(one, pooljobs), strict=True):
            hashes.append(code)
            counts[job[1]].update(c)
            if len(hashes) % 256 == 0:
                print(split, len(hashes), dict(counts), flush=True)
    if source() != start:
        raise ValueError("drift")
    mark(split).write_text(
        encode({"hashes": hashes, "counts": counts, "source": start})
    )


if __name__ == "__main__":
    for split in sys.argv[2:]:
        main(split, int(sys.argv[1]))
