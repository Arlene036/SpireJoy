"""Fresh continuations test the sign of four-stream preferences, after training is specified."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, STREAM, encode
from g30_build import BUILD, TARGET
from g33_fixed import interval
from g35_menus import score
from g40_menus import OUT as OLD
from g40_menus import PRE, lock
from g43_design import OUT
from v8_collect import digest

BIN = BUILD / "target/release/examples/recheck43"


def build():
    src = TARGET.with_name("probe33.rs").read_text()
    # Skip three draws. Stream four must reproduce its full vector. Only
    # streams five through eight enter the independent confirmation.
    old = '"sweep" => 0..5,'
    if src.count(old) != 1:
        raise ValueError("runner changed")
    src = src.replace(old, '"sweep" => { for _ in 0..3 {next(&mut streams);} 4..9 },')
    TARGET.with_name("recheck43.rs").write_text(src)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "recheck43",
            "--locked",
            "--offline",
            "--release",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def new_values(menu):
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(PRE / "edges.json"),
    )
    path = OUT / ("recheck-" + menu["hero"] + str(menu["opening"]) + ".bin")
    data = subprocess.check_output(
        [
            BIN,
            PRE / "build.e2ew",
            PRE / "combat.e2ew",
            menu["hero"],
            str(menu["opening"]),
            "sweep",
            path,
            str(menu["index"]),
        ],
        env=env,
        timeout=240,
    )
    g, *forks = map(json.loads, data.splitlines())
    n = menu["n"]
    i = menu["index"]
    (choice,) = [m for m in g["picks"] if m[-1] == i]
    if (
        choice[2] != menu["opts"]
        or choice[3] != menu["actual"]
        or digest(path) != menu["file"]
    ):
        raise ValueError("different factual input")
    path.unlink()
    if [v["fork"] for v in forks] != [
        [i, choice[0], s, a, n] for s in range(4, 9) for a in range(n)
    ]:
        raise ValueError("partial sweep")
    if [score(v) for v in forks[:n]] != menu["values"][4]:
        raise ValueError("bridge stream did not reproduce")
    if any("cap" in v for v in forks[n:]):
        return None
    return np.asarray([score(v) for v in forks[n:]]).reshape(4, n, 7).tolist()


def comparison(a, b):
    if (
        a.shape != b.shape
        or a.ndim != 3
        or a.shape[0] != 4
        or a.shape[2] != 7
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("bad confirmation")
    qa = 0.5 * (a[:, :, 2] + a[:, :, 5])
    qb = 0.5 * (b[:, :, 2] + b[:, :, 5])
    x, y = np.where(((qa[:, :, None] - qa[:, None, :]) > 1e-9).all(0))
    if not len(x):
        return 0, None
    d = qb[:, x] - qb[:, y]
    return len(x), {
        "initial": float((qa[:, x] - qa[:, y]).mean()),
        "confirmed": float(d.mean()),
        "positive": float((d.mean(0) > 1e-9).mean()),
        "negative": float((d.mean(0) < -1e-9).mean()),
        "individual": float((d > 1e-9).mean()),
        "unanimous": float((d > 1e-9).all(0).mean()),
        "floor": float((b[:, x, 6] - b[:, y, 6]).mean()),
        "act1": float((b[:, x, 3] - b[:, y, 3]).mean()),
    }


def run(n):
    panel = json.loads((OLD / "panel.json").read_text())
    stamps = lock()
    if any(panel[k] != v for k, v in stamps.items()):
        raise ValueError("invalid panel")
    stamps.update(recheck=digest(BIN), code=digest(Path(__file__)))
    result = {"inputs": stamps}
    root = OUT / "confirmation"
    root.mkdir(exist_ok=True)

    def replay(m):
        path = root / (m["hero"] + str(m["opening"]) + ".json")
        if not path.exists():
            val = new_values(m)
            path.write_text(encode([stamps, m["file"], val]))
        header, ref, v = json.loads(path.read_text())
        if header != stamps or ref != m["file"]:
            raise ValueError("mixed panel replays")
        return v

    with ThreadPoolExecutor(n) as pool:
        for h in HEROES:
            menus = panel[h]
            cells = []
            caps = count = opts = 0
            for menu, v in zip(menus, pool.map(replay, menus), strict=True):
                if v is None:
                    caps += 1
                    continue
                opts += menu["n"]
                size, x = comparison(np.array(menu["values"])[1:], np.array(v))
                if size:
                    cells.append(x)
                    count += size
            result[h] = dict(
                menus=len(menus),
                options=opts,
                censored=caps,
                usable=len(cells),
                pairs=count,
                **{f: interval([v[f] for v in cells]) for f in cells[0]},
            )
            print(h, count, result[h]["positive"], flush=True)
    Path("results/graph43-recheck.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    build()
    run(int(sys.argv[1]))
