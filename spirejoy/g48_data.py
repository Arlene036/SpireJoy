"""Matched continuations across encounters with an exact replay of each factual action."""

import json
import os
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, encode
from g46_play import OLD, actor
from g47_play import ARMS, config, model, module_paths
from g47_probes import install
from g48_branch import BIN
from joyrm.hard35 import damage
from joyrm.settled30 import credit, evaluate, scalar, window
from v8_collect import digest
from v9_data import decode

OUT = Path("runs/g48")
SPLIT = {
    "pilot": (138010000, 12),
    "train": (138100000, 1536),
    "panel": (138200000, 384),
}
TEST = [s + i for s in (138301000, 138504000, 138702000, 138901000) for i in range(250)]
PARENT = "carry47"
install()


def setup(h, s, stream, mode, path, binary):
    b, d, t, c = actor(ARMS[PARENT][0])
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_CHOICE44=str(c),
        SPIRE_STATIC45=str(OLD / "content.json"),
        SPIRE_SPLIT47="rank",
        SPIRE_GAIN47=str(config(PARENT)["gain"]),
        SPIRE_TEMP47="1.0",
        SPIRE_RELATION=str(d / "edges.json"),
    )
    for name, folder in module_paths(PARENT).items():
        env["SPIRE_" + name.upper() + ("45" if name in ("turn", "draft") else "47")] = (
            str(folder / "model.json")
        )
    return [
        binary,
        b / "build.e2ew",
        t / "combat.e2ew",
        h,
        str(s),
        mode,
        path,
        "--draft",
        d / "build.e2ew",
    ], env


def lock():
    m = model(PARENT)
    if (
        m
        != json.loads(Path("results/graph47.json").read_text())["locks"][PARENT][
            "model"
        ]
    ):
        raise ValueError("different parent")
    return {
        "model": m,
        "runner": digest(BIN),
        "stream": 1181,
        "files": {
            p: digest(Path(p))
            for p in (
                "GRAPH48_PLAN.md",
                "g48_branch.py",
                "g48_data.py",
                "g47_runner.py",
                "g47_play.py",
                "g47_probes.py",
                "joyrm/settled30.py",
                "joyrm/hard35.py",
                "v9_score.py",
                "v9_data.py",
            )
        },
    }


def jobs(tag):
    s, n = SPLIT[tag]
    return [(tag, h, s + i, i % 6) for i in range(n) for h in HEROES]


def path(job):
    tag, h, s, _ = job
    return OUT / tag / f"{h}-{s}.json"


def labels(g, forks, states):
    table = {}
    for r in states:
        if r["dtype"] == 10:
            continue
        i = r["index"]
        n = r["n_classes"]
        chunk = forks[: 1 + 2 * n]
        del forks[: 1 + 2 * n]
        if len(chunk) != 1 + 2 * n:
            raise ValueError("incomplete branch")
        first = chunk[0]
        _, act, _, _, _, room = first["fork"]
        if [v["fork"] for v in chunk] != [[i, act, 0, r["a"], n, room]] + [
            [i, act, t, a, n, room] for t in (1, 2) for a in range(n)
        ]:
            raise ValueError("unmatched action")
        if any(g[k] != first[k] for k in ("bosses", "floor", "won", "deck")):
            raise ValueError("mismatched factual outcome")
        if any("cap" in x for x in chunk):
            raise ValueError("censored")
        vals = []
        for x in chunk[1:]:
            v = evaluate(x, full=True)
            q = [v["won"], v["joy"], v["cleared"], v["acts"]]
            if room is not None:
                b = x["bosses"][str(room)]
                q.extend(
                    [
                        int(b["cleared"]),
                        scalar(credit(b, limit=window(b, True))[0]),
                        damage(b),
                    ]
                )
            vals.append(q)
        table[i] = {
            "returns": [vals[:n], vals[n:]],
            "act": act,
            "room": None if room is None else g["bosses"][str(room)]["room"],
            "actual": r["a"],
        }
    if forks:
        raise ValueError("missing state")
    return table


def collect(job):
    _tag, h, s, group = job
    dst = path(job)
    z = dst.with_suffix(".z")
    if dst.exists():
        x = json.loads(dst.read_text())
        if digest(z) != x["digest"]:
            raise ValueError("mismatched tokens")
        return len(x["menus"])
    with TemporaryDirectory(dir=dst.parent) as tmp:
        raw = Path(tmp) / "rows"
        cmd, env = setup(h, s, 1181, "sweep", raw, BIN)
        env["SPIRE_GROUP48"] = str(group)
        payload = subprocess.check_output(cmd, env=env, timeout=180)
        g, *forks = map(json.loads, payload.splitlines())
        if "cap" in g:
            raise ValueError("censored start")
        items = labels(g, forks, decode(raw))
        z.write_bytes(zlib.compress(raw.read_bytes(), 1))
        meta = {
            "menus": items,
            "group": group,
            "floor": g["floor"],
            "won": int(g["won"]),
            "acts": evaluate(g, full=True)["acts"],
            "digest": digest(z),
        }
        end = Path(tmp) / "record"
        end.write_text(encode(meta))
        end.replace(dst)
    return len(items)


def run(tag, workers):
    root = OUT / tag
    root.mkdir(exist_ok=True, parents=True)
    f = root / "source.json"
    src = lock()
    if f.exists() and json.loads(f.read_text()) != src:
        raise ValueError("collection inputs changed")
    f.write_text(encode(src))
    tasks = jobs(tag)
    n = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, m in enumerate(pool.map(collect, tasks), 1):
            n += m
            if i % 96 == 0 or i == len(tasks):
                print(tag, i, n, flush=True)
    if lock() != src:
        raise ValueError("changed collector")
    (root / "complete.json").write_text(
        encode({str(path(t)): digest(path(t)) for t in tasks})
    )


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
