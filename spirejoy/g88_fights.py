"""Independent first-elite and Act 2 probes with fixed Middle continuations."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset as first_battle
from g56_policy import offset
from g85_boss import metrics
from g87_schedule import entrance
from g88_play import BASE, settings, stamp
from v8_collect import digest
from v9_data import decode

START = 217710000
LIMIT = 1792
N = 48
ROOT = BASE / "fights"
PANEL = Path("results/graph88-fights.json")


def root(job):
    h, s = job
    c, e = settings("middle", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"]:
        raise ValueError("nonfresh")
    r = {"actions": g["trace54"], "gates": g["gates54"]}
    return {a: entrance(r, a) for a in (1, 2)}


def sweep(job):
    h, s, act, j = job
    c, e = settings("middle", h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_FORK53="1,2", SPIRE_REPS53="3")
    with TemporaryDirectory() as d:
        p = Path(d) / "sweep"
        c[5:7] = ["sweep", p, str(j)]
        g, *arms = map(json.loads, execute(c, e).stdout.splitlines())
        snap = next(x for x in decode(p) if x["index"] == j)
    k, idx, n = g["trace54"][j]
    f = first_battle(g, j, True)
    if (
        snap["a"] != idx
        or snap["dtype"] != k
        or snap["n_classes"] != n
        or not snap["is_combat"]
        or any(arms[idx][t] != g[t] for t in ("won", "bosses", "floor", "deck"))
        or [a["fork"] for a in arms]
        != [[j, act, u, i, n] for u in range(3) for i in range(n)]
        or any(
            a["practice"]
            or a["retry"]
            or a["bosses"][str(f)]["act"] != act
            or any(a["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f))
            for a in arms
        )
    ):
        raise ValueError("mismatched sweep")
    if any("cap" in a for a in arms):
        return None
    edge = np.zeros((n, 10), np.float32)
    edge[:, 0] = offset(next(x[5] for x in g["probes51"] if x[0] == j))
    y = np.array([metrics(a, f) for a in arms[n:]]).reshape(2, n, -1)
    path = ROOT / f"{h}-{act}-{s}.npz"
    np.savez_compressed(path, **snap, edge=edge, returns=y)
    return {"file": path.name, "hash": digest(path), "options": n}


def main(workers):
    ROOT.mkdir(exist_ok=True, parents=True)
    out = {"code": digest(Path(__file__)), "actor": stamp("middle"), "heroes": {}}
    with ProcessPoolExecutor(workers) as pool:
        for h in HEROES:
            by = out["heroes"][h] = {}
            jobs = {a: [] for a in (1, 2)}
            for i in range(0, LIMIT, 64):
                starts = [(h, s) for s in range(START + i, START + i + 64)]
                for (_, s), candidate in zip(
                    starts, pool.map(root, starts), strict=True
                ):
                    for a in (2, 1):
                        if candidate[a] is not None and len(jobs[a]) < N:
                            jobs[a].append((h, s, a, candidate[a]))
                            break
                if all(len(t) == N for t in jobs.values()):
                    break
            for a in (1, 2):
                menus = list(pool.map(sweep, jobs[a]))
                by[str(a)] = {"attempted": len(menus), "valid": [m for m in menus if m]}
                print(h, a, len(menus), sum(bool(m) for m in menus), flush=True)
    PANEL.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
