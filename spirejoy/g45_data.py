"""Freeze paired outcomes before training. Only simulator-provided public tokens are model inputs."""

import json
import os
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode
from g44_data import battles
from g44_play import POLICIES, routes
from g45_build import BIN
from v8_collect import digest
from v9_data import decode

OUT = Path("runs/g45")
START = POLICIES["joint44"]
SPLIT = {"pilot": (135000000, 8), "train": (135100000, 768), "panel": (135200000, 192)}
TEST = [x + i for x in (135303000, 135901000, 135503000, 135701000) for i in range(250)]


def lock():
    model = routes(START)
    if (
        model
        != json.loads(Path("results/graph44.json").read_text())["locks"]["joint44"][
            "model"
        ]
    ):
        raise ValueError("baseline changed")
    return {
        "model": model,
        "runner": digest(BIN),
        "stream": 903,
        "files": {
            k: digest(Path(k))
            for k in (
                "g44_data.py",
                "g45_build.py",
                "g45_data.py",
                "joyrm/settled30.py",
                "joyrm/hard35.py",
                "v9_score.py",
            )
        },
    }


def jobs(tag):
    base, n = SPLIT[tag]
    return [(tag, h, s) for s in range(base, base + n) for h in HEROES]


def path(job):
    tag, h, s = job
    return OUT / tag / f"{h}-{s}.json"


def turn_stats(events, turn, clear):
    hit = block = 0
    for _, (t, _, _, e) in events:
        if t != turn:
            continue
        if e[0] == "hit" and e[4]:
            hit += max(0, e[2] - max(0, e[3]))
        if e[0] == "incoming":
            block += e[1]
    return [hit, block, int(clear and all(t <= turn for _, (t, *_) in events))]


def labels(g):
    table = battles(g)
    for i, room, turn, offset, _, variants in g["combat_panel"]:
        if i not in table:
            continue
        m = table[i]
        before = g["bosses"][str(room)]["events"][:offset]
        n = len(m["returns"][0])
        for rep, a, win, events, _, _ in variants[n:]:
            m["returns"][rep - 1][a].extend(turn_stats(before + events, turn, win))
    return table


def collect(job):
    _tag, h, s = job
    p = path(job)
    z = p.with_suffix(".z")
    if p.exists():
        r = json.loads(p.read_text())
        if r["digest"] != digest(z):
            raise ValueError("damaged row")
        return len(r["menus"])
    b, d, t, c = START
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_CHOICE44=str(c),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_COMBAT_PANEL="1",
        SPIRE_STREAM="903",
        SPIRE_RELATION=str(d / "edges.json"),
    )
    with TemporaryDirectory(dir=p.parent) as tmp:
        raw = Path(tmp) / "rows"
        g = json.loads(
            subprocess.check_output(
                [
                    BIN,
                    b / "build.e2ew",
                    t / "combat.e2ew",
                    h,
                    str(s),
                    "trace-cal",
                    raw,
                    "--draft",
                    d / "build.e2ew",
                ],
                env=env,
                timeout=180,
            )
        )
        by = labels(g)
        seen = set()
        for row in decode(raw):
            if row["dtype"] == 10:
                continue
            i = row["index"]
            if row["dtype"] != 1:
                raise ValueError("bad route")
            if i not in by:
                continue
            if (
                row["a"] != by[i]["actual"]
                or len(by[i]["returns"][0]) != row["n_classes"]
                or i in seen
            ):
                raise ValueError("unmatched action")
            seen.add(i)
        if by.keys() != seen:
            raise ValueError("missing row")
        z.write_bytes(zlib.compress(raw.read_bytes(), 1))
        meta = {
            "won": int(g["won"]),
            "floor": g["floor"],
            "cap": int("cap" in g),
            "attempted": len(g["combat_panel"]),
            "digest": digest(z),
            "menus": by,
        }
        temp = Path(tmp) / "record"
        temp.write_text(encode(meta))
        temp.replace(p)
    return len(seen)


def run(tag, workers):
    f = OUT / tag
    f.mkdir(exist_ok=True, parents=True)
    info = lock()
    manifest = f / "source.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != info:
            raise ValueError("different collection inputs")
    else:
        manifest.write_text(encode(info))
    todo = jobs(tag)
    total = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, n in enumerate(pool.map(collect, todo), 1):
            total += n
            if i % 64 == 0 or i == len(todo):
                print(tag, i, total, flush=True)
    if lock() != info:
        raise ValueError("collector changed")
    (f / "complete.json").write_text(
        encode({str(path(j)): digest(path(j)) for j in todo})
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
