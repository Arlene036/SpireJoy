"""Post hoc decoding diagnosis on the same confirmation openings, both towers."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g30_build import BIN
from g30_eval import OUT, POLICIES, lock, performance
from g30_pair_eval import CASES, read
from joyrm.scratch27 import evaluate

METRICS = ("won", "act1", "act2", "floor", "joy", "productive", "cap")


def play(job):
    arm, hero, s = job
    policy = POLICIES[arm]
    env = dict(
        os.environ,
        SPIRE_STREAM=str(STREAM),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(policy / "edges.json"),
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    data = json.loads(
        subprocess.check_output(
            [
                BIN,
                policy / "build.e2ew",
                policy / "combat.e2ew",
                hero,
                str(s),
                "trace-eval",
                "-",
            ],
            env=env,
            timeout=120,
        )
    )
    r = evaluate(data)
    return dict(
        opening=s,
        floor=data["floor"],
        act1=int(r["acts"] >= 1),
        act2=int(r["acts"] >= 2),
        cap=int("cap" in data),
        **r,
        **performance(data),
    )


def main():
    POLICIES["rank"] = OUT / "rank" / "step64"
    result = {}
    with ThreadPoolExecutor(5) as pool:
        for h in HEROES:
            rows = {}
            delta = {}
            for k in ("rank", "settled"):
                rows[k + "-sample"] = read(k)[h]
                rows[k] = list(pool.map(play, [(k, h, s) for s in CASES]))
                print(h, k, mean(x["floor"] for x in rows[k]), flush=True)
                delta[k] = contrast(rows[k], rows[k + "-sample"], METRICS)
            delta["rank-settled"] = contrast(rows["rank"], rows["settled"], METRICS)
            result[h] = {
                "greedy_minus_sample": {k: delta[k] for k in ("rank", "settled")},
                "greedy_rank_minus_settled": delta["rank-settled"],
                "means": {
                    k: {m: mean(x[m] for x in values) for m in METRICS}
                    for k, values in rows.items()
                },
            }
    result["locks"] = {k: lock(k) for k in ("rank", "settled")}
    result["per_hero"] = len(CASES)
    Path("results/graph30-greedy.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
