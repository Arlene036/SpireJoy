"""Measure how often the ending feature can distinguish options in real fights."""

import json
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import g143_play as play
from g26_eval import HEROES, encode
from v8_collect import digest


def adjusted(scores, ends):
    if (
        len(scores) != 3
        or len(ends) != 3
        or any(s not in (-2, -1, 0, 1) for t in ends for s in t)
    ):
        raise ValueError("invalid world")
    result = []
    for row, status in zip(scores, ends, strict=True):
        if -2 in status:
            result.append(row)
            continue
        q = [x + 72 * y for x, y in zip(row, status, strict=True)]
        best = max(q)
        result.append([max(-108, x - best) for x in q])
    return result


def measure(job):
    k, h, s, sha = job
    p = play.path(k, h, s)
    if digest(p) != sha:
        raise ValueError("changed episode")
    g = json.loads(zlib.decompress(p.read_bytes()))
    rows = defaultdict(list)
    for j, b, _, kind, _, chosen, (scores, ends), _ in g["probes51"]:
        alt = adjusted(scores, ends)
        if chosen != (scores if k == "fit" else alt):
            raise ValueError(("adjustment", s, j))
        rows[b].append(
            (
                kind,
                scores != alt,
                any(-2 in v for v in ends),
                any(1 in v for v in ends),
                any(-1 in v for v in ends),
            )
        )
    data = defaultdict(Counter)
    for i, x in g["bosses"].items():
        menus = rows.pop(int(i), [])
        result = "clear" if x["cleared"] else "loss"
        for key in [result, "boss_" + result] if x["room"] == "boss" else [result]:
            counts = data[key]
            counts["fights"] += 1
            counts["probed"] += int(bool(menus))
            counts["visible"] += int(any(m[1] for m in menus))
            counts["projected_win"] += int(any(m[3] for m in menus))
            counts["projected_loss"] += int(any(m[4] for m in menus))
            counts["no_opening_effect"] += int(bool(menus) and not menus[0][1])
            counts["unknown"] += sum(int(m[2]) for m in menus)
            counts["menus"] += len(menus)
            counts["changed"] += sum(m[1] for m in menus)
    if rows:
        raise ValueError("orphan probe")
    return dict(data)


def main(n):
    doc = {
        "source": {
            f: digest(Path(f))
            for f in ("g143_visibility.py", "g143_runner.py", "g143_play.py")
        },
        "groups": {},
    }
    with ProcessPoolExecutor(n) as pool:
        for k in ("fit", "joint"):
            src = play.file(k)
            doc["source"][str(src)] = digest(src)
            data = play.read(k)
            for h in HEROES:
                totals = defaultdict(Counter)
                jobs = [(k, h, r["opening"], r["event_hash"]) for r in data[h]]
                for groups in pool.map(measure, jobs, chunksize=16):
                    for key, counts in groups.items():
                        totals[key].update(counts)
                doc["groups"][k + "/" + h] = dict(totals)
                print(k, h, totals["loss"], flush=True)
    Path("results/graph143-visibility.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
