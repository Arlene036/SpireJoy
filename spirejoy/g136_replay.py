"""Can the trained combat policy finish a fixed late game on fresh policy streams?"""

import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import g135_late as late
import g136_bank as bank
import g136_play as play
from g26_eval import encode
from g65_panel import paired
from g128_data import thaw
from joyrm.settled30 import evaluate
from v8_collect import digest

KEYS = ("guard", "reverse", "shuffle", "soft")
STREAMS = range(136900000, 136900016)
OUT = Path("results/graph136-replay.json")


def eligible(part):
    return [t for t in bank.jobs(part) if t[3] in ("a3", "final")]


def inputs(job):
    _part, _h, s, stage, idx, sha = job
    path = bank.natural.path(job[:3])
    if digest(path) != sha or s in play.TEST:
        raise ValueError("opening mismatch")
    g = bank.read(path)["game"]
    j = bank.turns(g, idx)[0][0]
    menus = bank.read(bank.path(job))["menus"]
    row = thaw(
        next(t["row"] for t in menus if t["role"] == "combat" and t["tag"] == stage)
    )
    if row["index"] != j:
        raise ValueError("wrong first menu")
    return g["trace54"][:j], {k: b for k, b in g["bosses"].items() if int(k) < idx}, row


def sample(task):
    job, key = task
    part, h, s, tag, idx, _ = job
    prefix, past, row = inputs(job)
    trajectories = set()
    counts = Counter()
    scores = []
    with patch.object(late, "play", play):
        for stream in STREAMS:
            g = late.run(key, h, s, stream, prefix, row)
            if (
                any(g["bosses"][i] != b for i, b in past.items())
                or late.probe(g, len(prefix))[1] != idx
            ):
                raise ValueError("boss state drift")
            seen, won, j = bank.boss_credit(g, idx)
            if not seen:
                raise ValueError("vanished boss")
            if tag == "final" and won != int(g["won"]):
                raise ValueError("inconsistent terminal status")
            trajectories.add(encode(g["trace54"][len(prefix) :]))
            scores.append(j)
            counts.update(
                n=1,
                boss=won,
                win=int(g["won"]),
                joy_win=int(g["won"] and evaluate(g, full=True)["joy"] >= 0.70),
            )
    return {
        "part": part,
        "hero": h,
        "opening": s,
        "tag": tag,
        "key": key,
        "prefix": sha256(encode(prefix).encode()).hexdigest(),
        "paths": len(trajectories),
        "quality": sum(scores) / len(scores),
        "counts": counts,
    }


def aggregate(rows):
    groups = defaultdict(dict)
    for item in rows:
        k = item["part"] + "/" + item["hero"] + "/" + item["tag"]
        open_id = item["opening"], item["prefix"]
        group = groups[k].setdefault(open_id, {})
        if item["key"] in group:
            raise ValueError("duplicate start")
        group[item["key"]] = item
    result = {}
    for k, v in groups.items():
        if any(set(d) != set(KEYS) for d in v.values()):
            raise ValueError("unpaired start")
        result[k] = {}
        for a in KEYS:
            c = Counter()
            delta = []
            quality = []
            for d in v.values():
                x = d[a]
                c.update(x["counts"])
                c.update(paths=x["paths"])
                delta.append(
                    (x["counts"]["boss"] - d["guard"]["counts"]["boss"]) / len(STREAMS)
                )
                quality.append(x["quality"] - d["guard"]["quality"])
            result[k][a] = {
                "counts": c,
                "openings": len(v),
                "boss_delta": paired(delta),
                "quality_delta": paired(quality),
            }
    return result


def main(workers):
    source = {
        str(p): digest(Path(p))
        for p in (
            "g136_replay.py",
            "g135_late.py",
            "g136_bank.py",
            "g136_open.py",
            "g136_play.py",
            "joyrm/settled30.py",
            "g65_panel.py",
            bank.mark("train"),
            bank.mark("hold"),
        )
    }
    actors = {k: play.stamp(k) for k in KEYS}
    tasks = [(j, k) for part in ("train", "hold") for j in eligible(part) for k in KEYS]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i, r in enumerate(pool.map(sample, tasks), 1):
            rows.append(r)
            if i % 20 == 0:
                print(i, len(tasks), flush=True)
    totals = aggregate(rows)
    out = {
        "source": source,
        "actors": actors,
        "streams": list(STREAMS),
        "groups": totals,
        "rows": rows,
    }
    if OUT.exists() and json.loads(OUT.read_text()) != out:
        raise ValueError("different result")
    OUT.write_text(encode(out) + "\n")
    print(encode(totals))


if __name__ == "__main__":
    main(int(sys.argv[1]))
