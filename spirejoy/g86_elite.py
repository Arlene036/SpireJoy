"""Post-plan diagnostic. Test the first Act 2 elite instead of the easy entrance.

Use Rank's held-out runs that reached Act 2. Inclusion never depends on whether
the first elite, a later elite or the game was won. Never train on these files.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import encode
from g53_screen import execute
from g86_eval import file, read
from g86_fights import ROOT, sweep
from g86_play import settings, stamp
from g86_signal import summarize
from v8_collect import digest


def first(r):
    h, s = r["hero"], r["opening"]
    cmd, env = settings("rank", h, s, False)
    env.update(SPIRE_TRAIL54="1")
    g = json.loads(execute(cmd, env).stdout)
    if g["restart62"] or any(g[t] != r[t] for t in ("floor", "won", "picks")):
        raise ValueError("wrong cohort")
    gates = g["gates54"]
    for i, (start, a, _, f, room) in enumerate(gates):
        if a != 2 or room != "elite" or f is None:
            continue
        path = g["trace54"]
        end = gates[i + 1][0] if i + 1 < len(gates) else len(path)
        at = next(
            (j for j in range(start, end) if path[j][0] in (1, 2) and path[j][2] > 1),
            None,
        )
        if at is None:
            return "no_choice"
        return sweep((h, s, a, at))
    return None


def stats(values):
    return {
        **summarize({"clear": values}),
        "all_pass": sum(int(v.all()) for v in values),
        "all_fail": sum(int(not v.any()) for v in values),
        "mixed_draw_only": sum(
            int((np.ptp(v, axis=1) == 0).all() and np.ptp(v) > 0) for v in values
        ),
    }


def load(records):
    for p in records:
        path = ROOT / p["file"]
        if digest(path) != p["hash"]:
            raise ValueError("changed continuation")
        with np.load(path, allow_pickle=False) as z:
            yield z["returns"][:, :, 0]


def main(n):
    p = Path("results/graph86-fights.json")
    main = json.loads(p.read_text())
    out = {
        "record": digest(file("rank")),
        "source": digest(Path(__file__)),
        "actor": stamp("rank"),
        "fights": digest(p),
        "heroes": {},
    }
    if out["actor"] != main["actor"]:
        raise ValueError("wrong actor")
    with ProcessPoolExecutor(n) as pool:
        for h, rows in read("rank").items():
            later = [r for r in rows if r["act1"]]
            results = list(pool.map(first, later))
            ok = [x for x in results if isinstance(x, dict)]
            group = main["heroes"][h]
            out["heroes"][h] = {
                "act2_starts": len(later),
                "no_choice": results.count("no_choice"),
                "sample": ok,
                "elite": stats(list(load(ok))),
                "reference": {
                    k: stats(list(load(r["valid"]))) for k, r in group.items()
                },
            }
            print(h, len(later), len(ok), flush=True)
    Path("results/graph86-elite.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
