"""Inference-only graph interventions on fresh sampled trajectories."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES
from g28_eval import contrast
from g41_eval import POLICIES, lock, read
from g41_report import save
from g41_swap import FIELDS, replay


def changed(a, b):
    for x, y in zip(a, b, strict=False):
        if x[:3] != y[:3]:
            raise ValueError("pre-choice drift")
        if x[3] != y[3]:
            return True
    if len(a) != len(b):
        raise ValueError("missing menu")
    return False


def inspect(k, pool):
    header = lock(k)
    base = read(k)
    coeff = json.loads((POLICIES[k] / "edges.json").read_text())["coefficients"]
    out = {"input": header}
    with TemporaryDirectory() as tmp:
        for h in HEROES:
            roots = base[h][1::4]
            jobs = [(k, k, h, r["opening"]) for r in roots]
            by = out[h] = {
                "n": len(roots),
                "reference": {f: sum(r[f] for r in roots) / len(roots) for f in FIELDS},
            }
            for factor in (0, 4):
                path = Path(tmp) / f"graph-{factor}.json"
                path.write_text(
                    json.dumps({"coefficients": [factor * v for v in coeff]})
                )
                trials = list(pool.map(partial(replay, edges=path), jobs))
                by[str(factor)] = {
                    "delta": contrast(trials, roots, FIELDS),
                    "changed": sum(
                        changed(x["picks"], y["picks"])
                        for x, y in zip(trials, roots, strict=True)
                    ),
                    "capped": sum(r["cap"] for r in trials),
                }
            print(k, h, by["0"]["changed"], by["4"]["changed"], flush=True)
    if header != lock(k):
        raise ValueError("actor changed")
    return out


def run(n):
    with ThreadPoolExecutor(n) as pool:
        save("-graph", {k: inspect(k, pool) for k in ("fade41", "hold41")})


if __name__ == "__main__":
    run(int(sys.argv[1]))
