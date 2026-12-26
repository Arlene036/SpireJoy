"""Audit the learned reluctance to skip on the strict policy's own visited states."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, STREAM, identity
from g30_rollout import collect
from g33_fixed import interval, prob
from g33_probe import BIN
from g35_menus import score
from g35_report import save
from g35_strict import MODELS
from v8_collect import digest

OPENINGS = range(125070000, 125070128)


def one(item):
    path, h, s = item
    actual = collect(path, h, s, STREAM)[1]
    menu = next(
        (
            x
            for x in actual["picks"]
            if x[0] == 1 and x[1] >= 4 and {a for a, _ in x[2]} == {17, 18}
        ),
        None,
    )
    if not menu:
        return None
    _, floor, options, choice, i = menu
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(path / "edges.json"),
    )
    with TemporaryDirectory() as tmp:
        data = subprocess.check_output(
            [
                BIN,
                path / "build.e2ew",
                path / "combat.e2ew",
                h,
                str(s),
                "sweep",
                Path(tmp) / "probe.bin",
                str(i),
            ],
            env=env,
            timeout=150,
        )
    g, *rows = map(json.loads, data.splitlines())
    n = len(options)
    if g != actual or [v["fork"] for v in rows] != [
        [i, 1, t, a, n] for t in range(5) for a in range(n)
    ]:
        raise ValueError("missing branch")
    if any(
        g[k] != rows[choice][k] for k in ("bosses", "deck", "won", "floor", "removals")
    ):
        raise ValueError("inconsistent observed action")
    edge = next(e for e in g["kg"] if e[0] == i)
    (skip,) = [a for a, (kind, _) in enumerate(options) if kind == 18]
    raw, z = map(np.asarray, (edge[3], edge[-1]))
    mask = np.arange(n) != skip
    prices = np.asarray([score(r) for r in rows[n:]]).reshape(4, n, 7)
    delta = prices[:, skip, :] - np.einsum(
        "tak,a->tk", prices[:, mask, :], prob(z[mask])
    )
    return {
        "floor": floor,
        "off": prob(raw)[skip],
        "on": prob(z)[skip],
        "boost": prob(raw + 4 * (z - raw))[skip],
        "n": n,
        "wins": int(prices[:, :, 5].sum()),
        "act1": int(prices[:, :, 3].sum()),
        "gain": delta.mean(0),
        "repeat": delta[:, 2],
    }


def report(workers):
    path = MODELS["finetune"]
    source = identity(path)
    result = {
        "model": source,
        "runner": digest(BIN),
        "source": digest(Path(__file__)),
        "per_hero": len(OPENINGS),
    }
    with ThreadPoolExecutor(workers) as pool:
        for h in HEROES:
            group = [x for x in pool.map(one, [(path, h, s) for s in OPENINGS]) if x]
            y = {
                "menus": len(group),
                "branches": 4 * sum(r["n"] for r in group),
                "wins": sum(r["wins"] for r in group),
                "act1": sum(r["act1"] for r in group),
            }
            for k in ("off", "on", "boost", "floor"):
                y[k] = interval([x[k] for x in group])
            for i, key in ((2, "joy"), (6, "depth"), (3, "pass1")):
                y[key] = interval([x["gain"][i] for x in group])
            y["positive"] = sum(int(x["gain"][2] > 1e-8) for x in group)
            y["consistent"] = sum(int(min(x["repeat"]) > 1e-8) for x in group)
            result[h] = y
            print(h, y, flush=True)
    if identity(path) != source:
        raise ValueError("changed policy")
    save("-skip", result)


if __name__ == "__main__":
    report(int(sys.argv[1]))
