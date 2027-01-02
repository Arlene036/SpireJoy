"""A fresh, deterministic census of natural A10 Boss opportunities."""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g136_play as start
from g26_eval import HEROES, encode
from g53_screen import execute
from g131_open import guard, read, save
from v8_collect import digest

ROOT = Path("runs/g137")
PARTS = {"train": range(329100000, 329108192), "hold": range(330100000, 330102048)}
TEST = [b + i for b in (331100000, 331300000, 331500000, 331700000) for i in range(250)]
STREAM = 137010000
BASE = ROOT / "natural"


def source():
    ids = [*PARTS["train"], *PARTS["hold"], *TEST]
    if len(ids) != len(set(ids)) or min(ids) <= max(start.TEST):
        raise ValueError("overlap")
    return {
        "actor": start.stamp("guard"),
        "files": {
            k: digest(Path(k))
            for k in ("g137_open.py", "g136_play.py", "g131_open.py", "g53_screen.py")
        },
    }


def jobs(part):
    return [(part, h, s) for s in PARTS[part] for h in HEROES]


def path(job):
    part, h, s = job
    return BASE / part / f"{h}-{s}.z"


def mark(part):
    return BASE / part / "index.json"


def sample(job):
    _part, h, s = job
    c, e = start.settings("guard", h, s, False)
    e.update(SPIRE_STREAM=str(STREAM), SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if g["restart62"] or g["practice"] or g["retry"] or g["end"] != len(g["trace54"]):
        raise ValueError("not natural")
    counters = Counter(games=1, win=int(g["won"]), cap=int("cap" in g))
    bosses = []
    for i in range(len(g["bosses"])):
        b = g["bosses"][str(i)]
        if b["room"] != "boss":
            continue
        tag = f"a{b['act']}"
        if tag == "a3" and counters[tag]:
            tag = "final"
        counters[tag] += 1
        counters[tag + "_win"] += int(b["cleared"])
        bosses.append((tag, i))
    return {
        "job": job,
        "counts": counters,
        "bosses": bosses,
        "game": g if bosses else None,
    }


def one(job):
    p = path(job)
    if not p.exists():
        save(p, sample(job))
    d = read(p)
    if tuple(d["job"]) != job:
        raise ValueError("different opening")
    return digest(p), d["counts"], d["bosses"]


def main(workers):
    src = source()
    with ProcessPoolExecutor(workers) as pool:
        for part in PARTS:
            guard(mark(part).parent, src)
            stats = defaultdict(Counter)
            entries = []
            for job, (sha, counts, bosses) in zip(
                jobs(part), pool.map(one, jobs(part)), strict=True
            ):
                stats[job[1]].update(counts)
                entries.append([job, sha, bosses, counts["cap"]])
                if len(entries) % 1024 == 0:
                    print(
                        part,
                        len(entries),
                        [
                            (
                                stats[h]["a2"],
                                stats[h]["a3"],
                                stats[h]["final"],
                                stats[h]["win"],
                            )
                            for h in HEROES
                        ],
                        flush=True,
                    )
            doc = {"source": src, "entries": entries, "counts": stats}
            p = mark(part)
            if source() != src or (p.exists() and json.loads(p.read_text()) != doc):
                raise ValueError("changed opening bank")
            tmp = p.with_suffix(".tmp")
            tmp.write_text(encode(doc))
            tmp.replace(p)
            print(part, encode(stats), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
