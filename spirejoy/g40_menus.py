"""First multi-option Act 1 menu from floor 4. Do not select on later survival."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import collect
from g33_probe import BIN
from g34_menus import read_row
from g35_menus import score
from g40_design import OUT, PRE
from v8_collect import digest

FIXED = range(130070000, 130070224)
ROOT = OUT / "menus"


def trace(item, *, root=ROOT, evaluate=score):
    hero, start = item
    actual = collect(PRE, hero, start, STREAM)[1]
    menu = next(
        (m for m in actual["picks"] if m[0] == 1 and m[1] >= 4 and len(m[2]) >= 2), None
    )
    if not menu:
        return None
    path = root / f"{hero}-{start}.bin"
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(PRE / "edges.json"),
    )
    for k in ("SPIRE_COMBAT_PANEL", "SPIRE_HARD30"):
        env.pop(k, None)
    data = subprocess.check_output(
        [
            BIN,
            PRE / "build.e2ew",
            PRE / "combat.e2ew",
            hero,
            str(start),
            "sweep",
            path,
            str(menu[-1]),
        ],
        env=env,
        timeout=150,
    )
    g, *rows = map(json.loads, data.splitlines())
    if g != actual or rows[0]["fork"][0] != menu[-1]:
        raise ValueError("wrong menu")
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
        "floor": menu[1],
        "n": n,
        "logits": graph[-1],
        "edge": graph[4],
        "opts": menu[2],
        "actual": menu[3],
        "values": np.asarray([evaluate(v) for v in rows]).reshape(5, n, 7).tolist(),
    }
    read_row(result, root=root)
    return result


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
                "g34_credit.py",
                "g35_menus.py",
            )
        },
    }


def run(n):
    ROOT.mkdir(exist_ok=False)
    d = lock()
    with ThreadPoolExecutor(n) as pool:
        for h in HEROES:
            d[h] = [
                r
                for r in pool.map(
                    partial(trace, root=ROOT, evaluate=score), [(h, s) for s in FIXED]
                )
                if r
            ]
            print(h, len(d[h]), flush=True)
    (OUT / "panel.json").write_text(encode(d))


if __name__ == "__main__":
    run(int(sys.argv[1]))
