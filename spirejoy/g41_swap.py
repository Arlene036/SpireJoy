"""Cross exported Build and Combat policies across 500 openings per hero, after training."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from g26_eval import HEROES, STREAM
from g28_eval import contrast
from g39_build import BIN
from g41_eval import POLICIES, lock, read
from g41_report import save
from joyrm.settled30 import evaluate

FIELDS = ("won", "act1", "act2", "floor", "complete_j", "skip_fraction")


def replay(job, *, edges=None):
    build, combat, h, s = job
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(STREAM),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(edges or POLICIES[build] / "edges.json"),
    )
    args = [
        BIN,
        POLICIES[build] / "build.e2ew",
        POLICIES[combat] / "combat.e2ew",
        h,
        str(s),
        "cal",
        "-",
    ]
    g = json.loads(subprocess.check_output(args, env=env, timeout=180))
    r = evaluate(g, full=True)
    n = sum(any(a == 18 for a, _ in m[2]) for m in g["picks"])
    return {
        "opening": s,
        "picks": g["picks"],
        "won": r["won"],
        "act1": int(r["acts"] > 0),
        "act2": int(r["acts"] > 1),
        "floor": g["floor"],
        "complete_j": r["joy"],
        "cap": int("cap" in g),
        "skip_fraction": sum(o[a][0] == 18 for _, _, o, a, _ in g["picks"]) / max(n, 1),
    }


def run(n):
    keys = ("strict41", "fade41", "hold41")
    locks = {k: lock(k) for k in keys}
    if len({v["model"]["edges"] for v in locks.values()}) != 1:
        raise ValueError("graph mismatch")
    base = {k: read(k) for k in keys}
    result = {"locks": locks}
    with ThreadPoolExecutor(n) as pool:
        for h in HEROES:
            panel = {}
            for k in keys:
                rows = base[k][h][::4]
                for r in rows[::100]:
                    check = replay((k, k, h, r["opening"]))
                    if any(abs(check[f] - r[f]) > 1e-7 for f in (*FIELDS, "cap")):
                        raise ValueError("self swap mismatch")
                panel[(k, k)] = rows
            comparisons = {}
            for k in keys[1:]:
                old = keys[0]
                for build, combat in ((k, old), (old, k)):
                    panel[build, combat] = list(
                        pool.map(
                            replay, [(build, combat, h, r["opening"]) for r in rows]
                        )
                    )
                comparisons[k] = {
                    "build_first": contrast(panel[k, old], panel[old, old], FIELDS),
                    "combat_second": contrast(panel[k, k], panel[k, old], FIELDS),
                    "combat_first": contrast(panel[old, k], panel[old, old], FIELDS),
                    "build_second": contrast(panel[k, k], panel[old, k], FIELDS),
                }
            result[h] = {
                "n": len(rows),
                "means": {
                    b + "-" + c: {
                        f: sum(r[f] for r in v) / len(v) for f in (*FIELDS, "cap")
                    }
                    for (b, c), v in panel.items()
                },
                "effects": comparisons,
            }
            print(h, len(rows), flush=True)
    if {k: lock(k) for k in keys} != locks:
        raise ValueError("changed actor")
    save("-swap", result)


if __name__ == "__main__":
    run(int(sys.argv[1]))
