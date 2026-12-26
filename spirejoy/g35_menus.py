"""Fresh fixed-menu panel. Reprice each continuation using all turns."""

import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from g26_eval import HEROES, encode
from g32_rollout import outcome
from g34_credit import total
from g34_menus import lock as previous
from g34_menus import trace
from g35_design import OUT
from v8_collect import digest

FIXED = range(125020000, 125020192)
ROOT = OUT / "menus"


def score(game):
    if "cap" in game:
        raise ValueError("capped suffix")
    short = dict(outcome(game), floor=game["floor"])
    x = dict(outcome(game, full=True), floor=game["floor"])
    return [
        total(short, "horizon"),
        total(x, "horizon"),
        x["joy"],
        float(x["acts"] >= 1),
        float(x["acts"] >= 2),
        float(x["won"]),
        float(x["floor"]),
    ]


def lock():
    return dict(previous(), protocol=digest(Path(__file__)))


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
