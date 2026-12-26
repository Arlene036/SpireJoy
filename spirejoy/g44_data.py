"""Freeze full legal menus and paired returns before any module is retrained."""

import json
import os
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode, identity
from g43_design import POLICIES
from g43_play import verify
from g44_build import BIN
from joyrm.hard35 import damage
from joyrm.settled30 import credit, evaluate, scalar, window
from v8_collect import digest
from v9_data import decode

PRE = POLICIES["practice43"]
OUT = Path("runs/g44")
SPLITS = {
    "pilot": (134000000, 16),
    "train": (134100000, 1536),
    "panel": (134200000, 256),
}
TEST = [s + i for s in (134303000, 134901000, 134503000, 134701000) for i in range(250)]


def lock():
    if (
        identity(PRE)
        != json.loads(Path("results/graph43.json").read_text())["locks"]["practice43"][
            "model"
        ]
    ):
        raise ValueError("wrong self-play checkpoint")
    return {
        "actor": identity(PRE),
        "inputs": {
            str(p): digest(Path(p))
            for p in (
                BIN,
                "g44_build.py",
                "g44_data.py",
                "g43_play.py",
                "joyrm/hard35.py",
                "joyrm/settled30.py",
                "joyrm/scratch27.py",
                "v9_score.py",
                "v9_data.py",
            )
        },
    }


def battles(g):
    by = {}
    for idx, key, _, offset, actual, trials in g["combat_panel"]:
        b = g["bosses"][str(key)]
        n = len(trials) // 3
        if (
            n < 2
            or idx in by
            or [r[:2] for r in trials]
            != [[rep, a] for rep in range(3) for a in range(n)]
        ):
            raise ValueError("partial combat panel")
        if trials[actual][2:5] != [
            b["cleared"],
            b["events"][offset:],
            b["observed"][offset:],
        ]:
            raise ValueError("unmatched battle replay")
        if any(v[-1] for v in trials):
            continue
        outcomes = []
        for _, _, cleared, events, obs, _ in trials[n:]:
            frag = {
                "events": b["events"][:offset] + events,
                "observed": b["observed"][:offset] + obs,
                "boss": b["boss"],
            }
            if len(frag["events"]) != len(frag["observed"]):
                raise ValueError("unaligned event stream")
            val = scalar(credit(frag, limit=window(frag, True))[0])
            outcomes.append([float(cleared), val, damage(frag)])
        by[idx] = {
            "returns": [outcomes[:n], outcomes[n:]],
            "actual": actual,
            "room": b["room"],
        }
    return by


def draft(g, forks):
    if bool(forks) != bool(g["picks"]):
        raise ValueError("draft omitted")
    if not forks:
        return {}
    i, n, actual = verify(g, forks)
    if n == 1 or any("cap" in v for v in forks):
        return {}
    vals = []
    for f in forks[n:]:
        v = evaluate(f, full=True)
        vals.append([v["won"], v["joy"], v["cleared"], v["acts"]])
    edges = {r[0]: r[4] for r in g["kg"]}
    return {
        i: {
            "returns": [vals[j : j + n] for j in range(0, len(vals), n)],
            "edge": edges[i],
            "actual": actual,
        }
    }


def folder(tag):
    return OUT / tag


def jobs(tag):
    s, n = SPLITS[tag]
    return [(tag, h, s + i) for i in range(n) for h in HEROES]


def path(job):
    tag, h, s = job
    return folder(tag) / f"{h}-{s}.json"


def collect(job):
    tag, h, s = job
    p = path(job)
    if p.exists():
        saved = json.loads(p.read_text())
        if digest(p.with_suffix(".z")) != saved["digest"]:
            raise ValueError("stale tokens")
        return len(saved["menus"])
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_COMBAT_PANEL="1",
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(PRE / "edges.json"),
        SPIRE_STREAM="733",
    )
    with TemporaryDirectory(dir=folder(tag)) as tmp:
        rows = Path(tmp) / "state"
        blob = subprocess.check_output(
            [BIN, PRE / "build.e2ew", PRE / "combat.e2ew", h, str(s), "sweep", rows],
            env=env,
            timeout=180,
        )
        g, *forks = map(json.loads, blob.splitlines())
        x = battles(g)
        y = draft(g, forks)
        menus = x | y
        if len(menus) != len(x) + len(y):
            raise ValueError("overlapping actions")
        seen = set()
        for r in decode(rows):
            j = r["index"]
            if j in menus:
                m = menus[j]
                if (
                    j in seen
                    or r["a"] != m["actual"]
                    or r["n_classes"] != len(m["returns"][0])
                    or (j in y) != (r["dtype"] == 10)
                    or (j in x) != (r["is_combat"])
                ):
                    raise ValueError("misaligned action row")
                seen.add(j)
                m["kind"] = r["dtype"]
        if seen != menus.keys():
            raise ValueError("missing decision")
        out = p.with_suffix(".z")
        out.write_bytes(zlib.compress(rows.read_bytes(), 1))
        record = {
            "digest": digest(out),
            "menus": menus,
            "won": int(g["won"]),
            "floor": g["floor"],
            "combat": len(g["combat_panel"]),
            "draft": int(bool(forks)),
            "cap": int("cap" in g),
        }
        temp = Path(tmp) / "out"
        temp.write_text(encode(record))
        temp.replace(p)
    return len(menus)


def run(tag, workers):
    f = folder(tag)
    f.mkdir(exist_ok=True, parents=True)
    info = lock()
    manifest = f / "source.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != info:
            raise ValueError("collection inputs changed")
    else:
        manifest.write_text(encode(info))
    tasks = jobs(tag)
    n = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, j in enumerate(pool.map(collect, tasks), 1):
            n += j
            if i % 128 == 0 or i == len(tasks):
                print(tag, i, n, flush=True)
    if info != lock():
        raise ValueError("collector changed")
    (f / "complete.json").write_text(
        encode({str(path(t)): digest(path(t)) for t in tasks})
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
