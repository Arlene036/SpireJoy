"""Development starts only. Compare search budgets and readout modes before locking training."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, encode
from g53_screen import execute
from g58_play import settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest

DEV = range(158000000, 158000128)
# worlds, repetitions, block, kill, potion, finish, second turn %, greedy
SEARCH = {
    "guard": (3, 4, 20, 110, 160, 150, 0, 0),
    "greedy": (3, 4, 20, 110, 160, 150, 0, 1),
    "delay": (3, 4, 20, 110, 160, 150, 65, 0),
    "delay_top": (3, 4, 20, 110, 160, 150, 65, 1),
    "spread": (6, 4, 20, 110, 160, 150, 50, 0),
    "save": (3, 4, 28, 90, 95, 520, 45, 0),
    "guard_top": (3, 8, 18, 100, 120, 360, 0, 1),
    "burst": (3, 4, 12, 75, 100, 520, 50, 0),
}


def apply(env, mode):
    w, r, b, k, c, f, d, g = SEARCH[mode]
    env.update(SPIRE_BLIND51=f"{w},{r},{b},{k},{c},{f},3,4", SPIRE_EXTRA54=str(d))
    return g


def trial(t):
    h, s, k = t
    cmd, env = settings("course", h, s, False)
    if apply(env, k):
        cmd[5] = "eval"
    if s == DEV[0]:
        env["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    if g["practice"] or g["retry"] or ("cap" in g and g["cap"][0] != "turns"):
        raise ValueError("invalid pilot")
    v = evaluate(g, full=True)
    return [
        g["floor"],
        int(v["acts"] > 0),
        int(v["acts"] > 1),
        v["won"],
        v["joy"],
        int("cap" in g),
    ]


def main(n):
    out = {
        "base": stamp("course"),
        "code": digest(Path(__file__)),
        "methods": SEARCH,
        "data": {},
    }
    with ProcessPoolExecutor(n) as pool:
        for k in SEARCH:
            out["data"][k] = {}
            for h in HEROES:
                d = list(pool.map(trial, [(h, s, k) for s in DEV]))
                f, a, b, w, j, c = zip(*d, strict=True)
                out["data"][k][h] = v = {
                    "n": len(d),
                    "floor": mean(f),
                    "act1": sum(a),
                    "act2": sum(b),
                    "won": sum(w),
                    "J": mean(j),
                    "caps": sum(c),
                }
                print(k, h, v, flush=True)
    Path("results/graph59-pilot.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
