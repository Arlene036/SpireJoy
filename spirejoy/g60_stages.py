"""Secondary paired check at the pure-J boundary and after strict W+J tuning."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g53_screen import execute
from g56_policy import MID
from g57_policy import path as prefix
from g59_policy import info, path
from g60_eval import file, read
from g60_pilot import configure
from g60_policy import TEST, hashes
from joyrm.settled30 import evaluate
from v8_collect import digest

FOLDERS = {
    "pre": prefix("strict", MID),
    "strict": path("strict"),
    "base": path("course"),
}
METRICS = ("won", "act1", "act2", "floor", "complete_j")


def sample(task):
    k, h, s = task
    cmd, env = configure(FOLDERS[k], h, s, STREAM, "unit")
    raw = execute(cmd, env).stdout
    g = json.loads(raw)
    if (
        g["practice"]
        or g["retry"]
        or ("cap" in g and (g["cap"][0] != "turns" or raw != execute(cmd, env).stdout))
    ):
        raise ValueError("invalid prefix replay")
    r = evaluate(g, full=True)
    return {
        "opening": s,
        "won": int(g["won"]),
        "floor": g["floor"],
        "act1": int(r["acts"] >= 1),
        "act2": int(r["acts"] >= 2),
        "complete_j": r["joy"],
        "picks": g["picks"],
    }


def main(n):
    info("strict")
    d = {k: read(k) for k in ("win", "base")}
    out = {
        "source": hashes(),
        "script": digest(Path(__file__)),
        "files": {k: digest(file(k)) for k in d},
        "tensors": {k: digest(f / "scratch.pt") for k, f in FOLDERS.items()},
    }
    for h in HEROES:
        for r in d["base"][h][:5]:
            probe = sample(("base", h, r["opening"]))
            if (
                any(r[k] != probe[k] for k in probe if k != "complete_j")
                or abs(r["complete_j"] - probe["complete_j"]) > 1e-12
            ):
                raise ValueError("stage metric mismatch")
    with ThreadPoolExecutor(n) as pool:
        for k in ("pre", "strict"):
            d[k] = {}
            for h in HEROES:
                d[k][h] = list(pool.map(sample, [(k, h, s) for s in TEST]))
                print(k, h, sum(x["act1"] for x in d[k][h]), flush=True)
    out["summary"] = {
        k: {
            h: {
                "n": len(rs),
                **{m: sum(x[m] for x in rs) for m in METRICS},
                "skip": sum(
                    menu[i][0] == 18 for r in rs for _, _, menu, i, _ in r["picks"]
                ),
                "menus": sum(len(r["picks"]) for r in rs),
            }
            for h, rs in by.items()
        }
        for k, by in d.items()
    }
    out["paired"] = {
        a + "-" + b: {h: contrast(d[a][h], d[b][h], METRICS) for h in HEROES}
        for a, b in (
            ("pre", "win"),
            ("strict", "pre"),
            ("strict", "win"),
            ("base", "strict"),
        )
    }
    Path("results/graph60-stages.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
