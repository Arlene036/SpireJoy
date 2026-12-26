"""Development-only matched planning trials. Keep train and evaluation separate."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_play import settings, stamp
from g56_runner import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g56")
PILOT = range(152000000, 152000128)
TEST = [b + s for b in (153100000, 153300000, 153500000, 153700000) for s in range(250)]
# credit, horizon discount, repeats, block, knockout, potion cost, combat completion
CONFIGS = {
    "base": (0, 0, 4, 20, 110, 160, 150),
    "guard": (1, 0, 4, 20, 110, 160, 150),
    "dual": (0, 50, 2, 20, 110, 160, 150),
    "both": (1, 50, 2, 20, 110, 160, 150),
    "finish": (1, 0, 4, 27, 90, 110, 540),
    "long": (1, 50, 2, 27, 90, 110, 540),
    "delay": (1, 85, 2, 27, 90, 110, 540),
    "burst": (1, 0, 4, 11, 70, 80, 450),
}


def config(cmd, env, k):
    cmd[0] = BIN
    credit, discount, reps, block, kill, cost, finish = CONFIGS[k]
    env["SPIRE_BLIND51"] = f"3,{reps},{block},{kill},{cost},{finish},3,1"
    env["SPIRE_EXTRA54"] = str(discount)
    if credit:
        env["SPIRE_CANCEL56"] = "1"
    return cmd, env


def job(args):
    k, h, s = args
    cmd, env = settings("rplan", h, s, False)
    old = cmd[0]
    config(cmd, env, k)
    if s < PILOT[0] + 2:
        env["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    if k == "base" and s < PILOT[0] + 4:
        cmd[0] = old
        if g != json.loads(execute(cmd, env).stdout):
            raise ValueError("base mismatch")
    if g["practice"] or g["retry"] or ("cap" in g and g["cap"][0] != "turns"):
        raise ValueError("incomplete pilot")
    v = evaluate(g, full=True)
    return (
        g["floor"],
        int(v["acts"] >= 1),
        int(v["acts"] >= 2),
        int(v["won"]),
        v["joy"],
        int("cap" in g),
    )


def main(n):
    out = {
        "parent": stamp("rplan"),
        "binary": digest(BIN),
        "configs": CONFIGS,
        "results": {},
    }
    with ProcessPoolExecutor(n) as pool:
        for k in CONFIGS:
            data = list(pool.map(job, [(k, h, s) for s in PILOT for h in HEROES]))
            out["results"][k] = {}
            for i, h in enumerate(HEROES):
                a, b, c, d, e, f = zip(*data[i::2], strict=True)
                out["results"][k][h] = [
                    mean(a),
                    sum(b),
                    sum(c),
                    sum(d),
                    mean(e),
                    sum(f),
                ]
            print(k, out["results"][k], flush=True)
    Path("results/graph56-pilot.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
