"""Fixed parent menus. Discover a candidate once and verify it on four other streams."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, STREAM, encode, identity
from g30_build import BUILD, TARGET
from g32_rollout import outcome
from g33_design import FIXED, OUT, PRE
from v8_collect import digest
from v9_data import decode

BIN = BUILD / "target/release/examples/probe33"
ROOT = OUT / "menus"


def build():
    src = TARGET.with_name("counter32.rs").read_text()
    if src.count('"sweep" => 0..1,') != 1:
        raise ValueError("wrong parent runner")
    path = TARGET.with_name("probe33.rs")
    path.write_text(src.replace('"sweep" => 0..1,', '"sweep" => 0..5,'))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "probe33",
            "--locked",
            "--release",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def score(game):
    x = outcome(game)
    return [
        0.5 * (x["joy"] + x["won"]) + 0.15 * x["elite"] + 0.35 * (x["acts"] > 0),
        x["joy"],
        float(x["acts"] > 0),
        float(x["won"]),
    ]


def trace(item):
    hero, start = item
    path = ROOT / f"{hero}-{start}.bin"
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(PRE / "edges.json"),
    )
    for k in ("SPIRE_COMBAT_PANEL", "SPIRE_HARD30"):
        env.pop(k, None)
    data = subprocess.check_output(
        [BIN, PRE / "build.e2ew", PRE / "combat.e2ew", hero, str(start), "sweep", path],
        env=env,
        timeout=150,
    )
    g, *rows = map(json.loads, data.splitlines())
    if not g["picks"]:
        if rows:
            raise ValueError("unexpected menu")
        return None
    i, act, _, _, n = rows[0]["fork"]
    if [v["fork"] for v in rows] != [
        [i, act, t, a, n] for t in range(5) for a in range(n)
    ]:
        raise ValueError("incomplete sweep")
    (menu,) = [x for x in g["picks"] if x[-1] == i]
    orig = rows[menu[3]]
    if any(g[k] != orig[k] for k in ("bosses", "deck", "won", "floor", "removals")) or [
        x[:4] for x in orig["picks"]
    ] != [x[:4] for x in g["picks"] if x[-1] > i]:
        raise ValueError("failed factual replay")
    if n < 2:
        return None
    graph = next(e for e in g["kg"] if e[0] == i)
    result = {
        "hero": hero,
        "opening": start,
        "file": digest(path),
        "index": i,
        "n": n,
        "logits": graph[-1],
        "edge": graph[4],
        "opts": menu[2],
        "actual": menu[3],
        "values": np.asarray([score(v) for v in rows]).reshape(5, n, 4).tolist(),
    }
    read_row(result)
    return result


def read_row(entry):
    path = ROOT / f"{entry['hero']}-{entry['opening']}.bin"
    if digest(path) != entry["file"]:
        raise ValueError("corrupt panel")
    (row,) = [r for r in decode(path) if r["index"] == entry["index"]]
    if (
        row["dtype"] != 10
        or entry["n"] != row["n_classes"]
        or np.max(np.abs(row["logits"] - entry["logits"])) > 5e-4
    ):
        raise ValueError("unmatched draft menu")
    row["edge"] = entry["edge"]
    return row


def lock():
    return {
        "parent": identity(PRE),
        "runner": digest(BIN),
        "collector": digest(Path(__file__)),
        "scorer": {
            k: digest(Path(k))
            for k in (
                "v9_score.py",
                "joyrm/settled30.py",
                "joyrm/scratch27.py",
                "g32_rollout.py",
            )
        },
    }


def run(n):
    ROOT.mkdir(exist_ok=False)
    data = lock()
    with ThreadPoolExecutor(n) as pool:
        for h in HEROES:
            data[h] = [r for r in pool.map(trace, [(h, s) for s in FIXED]) if r]
            print(h, len(data[h]), sum(x["n"] for x in data[h]) * 5, flush=True)
    (OUT / "panel.json").write_text(encode(data))


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(int(sys.argv[1]))
