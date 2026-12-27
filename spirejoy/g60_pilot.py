"""Development only. Verify identity before isolating temperatures by action family."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, STREAM, encode
from g53_screen import execute
from g56_policy import setup
from g59_play import stamp
from g59_policy import path
from g60_mix import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

DEV = range(160000000, 160000128)
# combat, draft, other build
TEMP = {
    "unit": (1.0, 1.0, 1.0),
    "fight": (0.3, 1.0, 1.0),
    "draft": (1.0, 3.0, 1.0),
    "both": (0.3, 3.0, 1.0),
    "route": (1.0, 1.0, 0.4),
    "all": (0.3, 3.0, 0.4),
    "low": (0.15, 2.0, 0.2),
    "high": (0.4, 5.0, 0.55),
}


def configure(folder, h, s, stream, mode, graph=True, audit=False):
    c, e = setup(folder, h, s, stream, "guard", graph, audit)
    c[0] = BIN
    e["SPIRE_FAMILIES60"] = ",".join(map(str, TEMP[mode]))
    return c, e


def one(task):
    h, s, k = task
    c, e = configure(path("course"), h, s, STREAM, k)
    g = json.loads(execute(c, e).stdout)
    if (
        k == "unit"
        and s < DEV.start + 6
        and g
        != json.loads(execute(*setup(path("course"), h, s, STREAM, "guard")).stdout)
    ):
        raise ValueError("unit control mismatch")
    if g["practice"] or g["retry"] or ("cap" in g and g["cap"][0] != "turns"):
        raise ValueError("unexpected treatment")
    r = evaluate(g, full=True)
    return [
        g["floor"],
        int(r["acts"] > 0),
        int(r["acts"] > 1),
        r["won"],
        r["joy"],
        sum(x[a][0] == 18 for _, _, x, a, _ in g["picks"]),
        len(g["picks"]),
        int("cap" in g),
    ]


def main(n):
    out = {
        "base": stamp("course"),
        "binary": digest(BIN),
        "code": digest(Path(__file__)),
        "temps": TEMP,
        "data": {},
    }
    with ProcessPoolExecutor(n) as pool:
        for k in TEMP:
            data = list(pool.map(one, [(h, s, k) for s in DEV for h in HEROES]))
            out["data"][k] = {}
            for i, h in enumerate(HEROES):
                f, a, b, w, j, l, m, c = zip(*data[i::2], strict=True)
                out["data"][k][h] = {
                    "floor": mean(f),
                    "n": len(f),
                    "act1": sum(a),
                    "act2": sum(b),
                    "won": sum(w),
                    "J": mean(j),
                    "skip": sum(l),
                    "menus": sum(m),
                    "caps": sum(c),
                }
                print(
                    k,
                    h,
                    sum(a),
                    sum(b),
                    sum(w),
                    sum(l),
                    sum(m),
                    round(mean(j), 4),
                    flush=True,
                )
    Path("results/graph60-pilot.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
