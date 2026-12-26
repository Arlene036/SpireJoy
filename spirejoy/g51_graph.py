"""Test reliance on the fixed graph and amplify it without changing any card labels."""

import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g44_report import graph_effect
from g51_clean import lock, policy, read
from g51_infer import BIN
from joyrm.settled30 import evaluate


def probabilities(v):
    x = np.exp(v - np.max(v))
    return x / x.sum()


def matched(job):
    r, boost = job
    p = policy("two51")[0]
    cmd = [
        BIN,
        p / "build.e2ew",
        p / "combat.e2ew",
        r["hero"],
        str(r["opening"]),
        "cal",
        "-",
        "--draft",
        p / "build.e2ew",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        SPIRE_TEMP47="0.45", SPIRE_STREAM=str(STREAM), VECLIB_MAXIMUM_THREADS="1"
    )
    table = []
    marks = Counter()
    for x in [p / "edges.json", p / "off.json", boost]:
        env["SPIRE_RELATION"] = str(x)
        g = json.loads(subprocess.check_output(cmd, env=env, timeout=90))
        v = evaluate(g, full=True)
        if "cap" in g or g["probes51"] or g["practice"] or g["retry"]:
            raise ValueError("not raw PPO")
        if not table:
            if (
                g["picks"] != r["picks"]
                or g["floor"] != r["floor"]
                or abs(v["joy"] - r["complete_j"]) > 1e-8
            ):
                raise ValueError("replication mismatch")
            for _, _, diff, raw, _, z in g["kg"]:
                if len(z) < 2:
                    continue
                low = np.asarray(raw)
                default = np.asarray(z)
                high = low + 4 * np.asarray(diff)
                marks.update(
                    n=1,
                    active=int(np.ptp(diff) > 1e-7),
                    rank=int(low.argmax() != default.argmax()),
                    high_rank=int(low.argmax() != high.argmax()),
                    tv=float(
                        0.5 * abs(probabilities(low) - probabilities(default)).sum()
                    ),
                    high_tv=float(
                        0.5 * abs(probabilities(low) - probabilities(high)).sum()
                    ),
                )
        table.append(
            {
                "opening": r["opening"],
                "floor": g["floor"],
                "won": int(g["won"]),
                "act1": int(v["acts"] > 0),
                "complete_j": v["joy"],
                "picks": g["picks"],
            }
        )
    return marks, table


def main(workers):
    rows = read("two51")
    weights = json.loads((policy("two51")[0] / "edges.json").read_text())
    res = {"lock": lock("two51"), "weights": weights}
    metrics = ("act1", "floor", "complete_j", "won")
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(workers) as pool:
        f = Path(tmp) / "amplified.json"
        f.write_text(encode({"coefficients": [4 * x for x in weights["coefficients"]]}))
        for h in HEROES:
            data = list(pool.map(matched, [(r, f) for r in rows[h]]))
            counts = Counter()
            for m, _ in data:
                counts.update(m)
            fact, off, boost = zip(*(x for _, x in data), strict=True)
            res[h] = {
                "fixed": counts,
                "changed": graph_effect(fact, off),
                "amplified_changed": graph_effect(boost, fact),
                "paired": contrast(fact, off, metrics),
                "amplified": contrast(boost, fact, metrics),
            }
            print(h, counts, flush=True)
    Path("results/graph51-graph.json").write_text(encode(res) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
