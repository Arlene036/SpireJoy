"""Hold the entire continuation actor fixed for three paired streams per sampled menu."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g52_play import BASE, lock, setup
from joyrm.settled30 import evaluate
from v8_collect import digest
from v9_data import decode

PANEL = BASE / "panel"
N = 512


def jobs():
    return [(h, 144100000 + i) for i in range(N) for h in HEROES]


def origin():
    return {"launcher": digest(Path(__file__)), "actor": lock("combat52"), "n": N}


def case(t):
    h, s = t
    dst = PANEL / f"{s}-{h}.npz"
    with TemporaryDirectory(dir=PANEL) as tmp:
        p = Path(tmp) / "rows"
        cmd, env = setup("combat52", h, s, "sweep", p, audit=False)
        g, *runs = map(
            json.loads, subprocess.check_output(cmd, env=env, timeout=180).splitlines()
        )
        if not runs:
            if g["picks"]:
                raise ValueError("missed menu")
            return None
        i, act, _, _, n = runs[0]["fork"]
        if [u["fork"] for u in runs] != [
            [i, act, j, a, n] for j in range(3) for a in range(n)
        ]:
            raise ValueError("missing option")
        a = next(x[3] for x in g["picks"] if x[4] == i)
        if any(g[k] != runs[a][k] for k in ("floor", "won", "bosses", "deck")):
            raise ValueError("different actual trajectory")
        if any("cap" in u for u in runs):
            raise ValueError("truncated")
        r = next(r for r in decode(p) if r["index"] == i)
        if r["dtype"] != 10 or r["n_classes"] != n or a != r["a"]:
            raise ValueError("misaligned root")
        edge = next(x[4] for x in g["kg"] if x[0] == i)
        q = np.array(
            [[int(x["won"]), evaluate(x, full=True)["joy"]] for x in runs]
        ).reshape(3, n, 2)
        np.savez_compressed(dst, **r, edge=edge, returns=q)
    return digest(dst)


def rows():
    data = json.loads((PANEL / "complete.json").read_text())
    if data["origin"] != origin():
        raise ValueError("changed panel")
    for (h, s), ident in zip(jobs(), data["hashes"], strict=True):
        if not ident:
            continue
        p = PANEL / f"{s}-{h}.npz"
        if digest(p) != ident:
            raise ValueError("modified root")
        with np.load(p) as f:
            r = {k: x.item() if x.ndim == 0 else x for k, x in f.items()}
        yield dict(r, hero=h, case=s)


if __name__ == "__main__":
    PANEL.mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        hashes = []
        for ident in pool.map(case, jobs()):
            hashes.append(ident)
            if not len(hashes) % 128:
                print(len(hashes), flush=True)
    (PANEL / "complete.json").write_text(encode({"origin": origin(), "hashes": hashes}))
