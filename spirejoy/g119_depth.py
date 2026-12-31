"""Post-hoc paired execution probe. Select by encounter order without reading victories."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g65_panel import paired
from g112_bank import start_key
from g117_encounters import run
from g119_entries import BASE, file, load
from g119_play import settings, stamp
from g119_rollouts import STREAMS
from v8_collect import digest

PROBES = (119050000, 119060000, 119070000)
ACTORS = ("parent", "combat_only")
OUT = Path("results/graph119-depth.json")


def choose(g, t):
    seen = set()
    for j, a, _, i, room in g["gates54"]:
        if a != 2 or i is None or j >= g["end"] or g["trace54"][j][0] not in (1, 2):
            continue
        n = i - t["first"] + 1
        if room == "monster" and n < 4:
            continue
        if room not in ("monster", "elite", "boss") or room in seen:
            continue
        seen.add(room)
        yield {
            **t,
            "number": n,
            "first": i,
            "key": start_key(g["bosses"][str(i)]),
            "room": room,
            "cut": g["trace54"][:j],
        }


def probe(t):
    g = run(t, STREAMS[0], "parent", actor=settings)
    out = []
    for entry in choose(g, t):

        def clear(k, s, entry=entry):
            b = run(entry, s, k, actor=settings)
            return (
                int(b["bosses"][str(entry["first"])]["cleared"])
                if "cap" not in b
                else None
            )

        samples = [[clear(k, s) for s in PROBES] for k in ACTORS]
        out.append([entry["room"], entry["number"], samples])
    return [t["hero"], t["opening"], out]


def summarize(rows):
    counts = {
        "entries": len(rows),
        "caps": sum(None in a or None in b for a, b in rows),
    }
    kept = [(a, b) for a, b in rows if None not in a and None not in b]
    if not kept:
        return counts
    n = len(PROBES)
    flat = [(x, y) for a, b in kept for x, y in zip(a, b, strict=True)]
    return dict(
        counts,
        runs=len(flat),
        parent=sum(x for x, y in flat),
        combat=sum(y for x, y in flat),
        gain=flat.count((0, 1)),
        loss=flat.count((1, 0)),
        mixed=sum(0 < sum(a) < n for a, b in kept),
        failed=sum(sum(a) == 0 for a, b in kept),
        delta=paired([(sum(b) - sum(a)) / n for a, b in kept]),
    )


def signature():
    return {
        "actors": {k: stamp(k)["source"] for k in ACTORS},
        "starts": digest(file("hold")),
        "discovery": STREAMS[0],
        "replays": list(PROBES),
        "code": {
            p: digest(Path(p))
            for p in ("g119_depth.py", "g117_encounters.py", "g119_play.py")
        },
    }


def report():
    p = BASE / "depth.jsonl"
    groups = {}
    seen = set()
    with p.open() as f:
        lock = json.loads(next(f))
        if lock != signature():
            raise ValueError("different execution")
        for t, line in zip(load("hold"), f, strict=True):
            h, s, turns = json.loads(line)
            if (h, s) != (t["hero"], t["opening"]):
                raise ValueError("mismatched opening")
            for room, n, samples in turns:
                key = h, s, room
                if (
                    key in seen
                    or (room == "monster" and n < 4)
                    or len(samples) != 2
                    or any(len(a) != len(PROBES) for a in samples)
                ):
                    raise ValueError("invalid checkpoint")
                seen.add(key)
                groups.setdefault((h, room), []).append(samples)
    return {
        "inputs": lock,
        "records": digest(p),
        **{
            h: {
                room: summarize(groups.get((h, room), []))
                for room in ("monster", "elite", "boss")
            }
            for h in HEROES
        },
    }


if __name__ == "__main__":
    p = BASE / "depth.jsonl"
    if not p.exists():
        with ThreadPoolExecutor(int(sys.argv[1])) as pool, p.open("x") as f:
            print(encode(signature()), file=f)
            for i, t in enumerate(pool.map(probe, load("hold")), 1):
                print(encode(t), file=f, flush=True)
                if i % 20 == 0:
                    print(i, flush=True)
    OUT.write_text(encode(report()) + "\n")
