"""Post-test localized build substitutions on the same starts as the split audit."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from g26_eval import HEROES, encode
from g28_eval import contrast
from g35_eval import timing
from g53_runner import GROUPS
from g53_screen import execute
from g58_eval import file, read
from g58_play import TEST, settings, stamp
from g58_split import FIELDS
from joyrm.scratch27 import evaluate
from v8_collect import digest

TESTED = ("map", "camp", "shop")


def one(job):
    k, h, s, prior = job
    cmd, env = settings("private", h, s)
    env.update(
        SPIRE_NAV53=str(settings("full", h, s)[0][1]),
        SPIRE_KIND53=",".join(map(str, GROUPS[k])),
    )
    p = execute(cmd, env)
    g = json.loads(p.stdout)
    if g["practice"] or g["retry"] or "cap" in g:
        raise ValueError(("invalid path", k, h, s))
    steps = [
        x
        for x in map(json.loads, p.stderr.splitlines())
        if isinstance(x, list) and len(x) == 4
    ]
    if len(steps) != g["end"]:
        raise ValueError("missing steps")
    v = evaluate(g)
    changed = int(sha256(encode(steps).encode()).hexdigest() != prior)
    reached = int(any(step[1] in GROUPS[k] for step in steps))
    if changed > reached:
        raise ValueError("unexpected decision")
    return {
        "opening": s,
        "changed": changed,
        "reached": reached,
        "won": v["won"],
        "floor": g["floor"],
        "act1": int(v["acts"] >= 1),
        "act2": int(v["acts"] >= 2),
        "complete_j": timing(g)["complete_j"],
    }


def main(n):
    ref = read("private")
    out = {
        "code": digest(Path(__file__)),
        "source": digest(file("private")),
        "locks": {k: stamp(k) for k in ("full", "private")},
        "types": {k: GROUPS[k] for k in TESTED},
    }
    with ProcessPoolExecutor(n) as pool:
        for k in TESTED:
            out[k] = {}
            for h in HEROES:
                tasks = [
                    (k, h, s, r["trace54"]) for s, r in zip(TEST, ref[h], strict=True)
                ]
                rows = list(pool.map(one, tasks, chunksize=4))
                r = {
                    f: sum(x[f] for x in rows)
                    for f in ("changed", "reached", "won", "act1", "act2")
                }
                r["difference"] = contrast(rows, ref[h], FIELDS)
                print(
                    k, h, r["act1"], r["changed"], r["difference"]["act1"], flush=True
                )
                out[k][h] = r
    Path("results/graph58-routes.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
