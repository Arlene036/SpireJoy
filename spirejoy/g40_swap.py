"""Decompose a held-out change in performance by swapping only the draft head and its encoder."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from g26_eval import HEROES, STREAM
from g28_eval import contrast
from g39_build import BIN
from g40_eval import POLICIES, lock, read
from g40_report import save
from joyrm.settled30 import evaluate

FIELDS = ("won", "act1", "act2", "floor", "complete_j", "skip_fraction")
KEYS = ("pre", "fork")


def replay(job):
    body, draft, h, s = job
    base = POLICIES[body]
    args = [
        BIN,
        base / "build.e2ew",
        base / "combat.e2ew",
        h,
        str(s),
        "cal",
        "-",
        "--draft",
        POLICIES[draft] / "build.e2ew",
    ]
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(STREAM),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(base / "edges.json"),
    )
    g = json.loads(subprocess.check_output(args, env=env, timeout=180))
    r = evaluate(g, full=True)
    n = sum(any(a == 18 for a, _ in m[2]) for m in g["picks"])
    return {
        "opening": s,
        "won": r["won"],
        "act1": int(r["acts"] > 0),
        "act2": int(r["acts"] > 1),
        "floor": g["floor"],
        "complete_j": r["joy"],
        "cap": int("cap" in g),
        "skip_fraction": sum(o[a][0] == 18 for _, _, o, a, _ in g["picks"]) / max(n, 1),
    }


def main(n):
    locks = {k: lock(k) for k in KEYS}
    if locks["pre"]["model"]["edges"] != locks["fork"]["model"]["edges"]:
        raise ValueError("incompatible graph")
    base = {k: read(k, True) for k in KEYS}
    summary = {"locks": locks}
    with ThreadPoolExecutor(n) as pool:
        for hero in HEROES:
            values = {}
            for body in KEYS:
                rows = base[body][hero][::2]
                for draft in KEYS:
                    if body == draft:
                        for row in rows[::100]:
                            r = replay((body, draft, hero, row["opening"]))
                            if any(abs(row[k] - r[k]) > 1e-7 for k in (*FIELDS, "cap")):
                                raise ValueError("failed self-swap")
                        values[body + "-" + draft] = rows
                    else:
                        values[body + "-" + draft] = list(
                            pool.map(
                                replay,
                                [(body, draft, hero, r["opening"]) for r in rows],
                            )
                        )
            summary[hero] = {
                "n": len(rows),
                "means": {
                    k: {f: sum(r[f] for r in v) / len(v) for f in (*FIELDS, "cap")}
                    for k, v in values.items()
                },
                "change_draft": {
                    b: contrast(values[b + "-fork"], values[b + "-pre"], FIELDS)
                    for b in KEYS
                },
                "change_rest": {
                    d: contrast(values["fork-" + d], values["pre-" + d], FIELDS)
                    for d in KEYS
                },
            }
            print(hero, summary[hero]["means"], flush=True)
    if {k: lock(k) for k in KEYS} != locks:
        raise ValueError("actor changed")
    save("-swap", summary)


if __name__ == "__main__":
    main(int(sys.argv[1]))
