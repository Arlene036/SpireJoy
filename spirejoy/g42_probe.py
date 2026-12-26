"""Secondary paired inference interventions. Use no variant for checkpoint selection."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from g26_eval import HEROES, STREAM, encode
from g28_eval import contrast
from g39_build import BIN
from g41_graph import changed
from g41_swap import FIELDS
from g42_eval import OUT, POLICIES, lock, read
from g42_report import save
from joyrm.settled30 import evaluate
from v8_collect import digest

KEYS = ("strict42", "joint42")
SETTINGS = {"off": (0, 1), "strong": (4, 1), "warm": (1, 1.5)}


def replay(job, *, edge, temp):
    k, h, s = job
    policy = POLICIES[k]
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(STREAM),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(edge),
        SPIRE_DRAFT38=str(temp),
    )
    g = json.loads(
        subprocess.check_output(
            [BIN, policy / "build.e2ew", policy / "combat.e2ew", h, str(s), "cal", "-"],
            env=env,
            timeout=180,
        )
    )
    result = evaluate(g, full=True)
    return {
        "opening": s,
        "picks": g["picks"],
        "floor": g["floor"],
        "won": result["won"],
        "complete_j": result["joy"],
        "act1": int(result["acts"] > 0),
        "act2": int(result["acts"] > 1),
        "cap": int("cap" in g),
        "skip_fraction": fraction(g["picks"]),
    }


def fraction(menus):
    eligible = [
        offers[a][0] == 18
        for _, _, offers, a, _ in menus
        if any(kind == 18 for kind, _ in offers)
    ]
    return sum(eligible) / max(len(eligible), 1)


def inspect(k, pool):
    rows = read(k)
    coef = json.loads((POLICIES[k] / "edges.json").read_text())["coefficients"]
    result = {}
    with TemporaryDirectory() as tmp:
        for h in HEROES:
            sample = rows[h][1::5]
            jobs = [(k, h, r["opening"]) for r in sample]
            for i in range(0, len(jobs), 40):
                v = replay(jobs[i], edge=POLICIES[k] / "edges.json", temp=1)
                if (
                    any(abs(v[x] - sample[i][x]) > 1e-7 for x in (*FIELDS, "cap"))
                    or v["picks"] != sample[i]["picks"]
                ):
                    raise ValueError("unexpected untreated replay")
            report = result[h] = {
                "n": len(sample),
                "reference": {
                    f: sum(r[f] for r in sample) / len(sample) for f in FIELDS
                },
            }
            for label, (gain, temp) in SETTINGS.items():
                edge = Path(tmp) / f"{label}.json"
                edge.write_text(encode({"coefficients": [gain * v for v in coef]}))
                outcomes = list(pool.map(partial(replay, edge=edge, temp=temp), jobs))
                report[label] = {
                    "delta": contrast(outcomes, sample, FIELDS),
                    "changed": sum(
                        changed(a["picks"], b["picks"])
                        for a, b in zip(outcomes, sample, strict=True)
                    ),
                    "capped": sum(r["cap"] for r in outcomes),
                }
            print(k, h, [report[u]["changed"] for u in SETTINGS], flush=True)
    return result


def main(keys, n):
    data = {}
    with ThreadPoolExecutor(n) as pool:
        for k in keys:
            path = OUT / (k + "-probe.json")
            meta = [lock(k), digest(Path(__file__)), digest(Path("g41_graph.py"))]
            if not path.exists():
                path.write_text(encode([meta, inspect(k, pool)]))
            before, info = json.loads(path.read_text())
            if before != meta or meta[0] != lock(k):
                raise ValueError("probe inputs drifted")
            data[k] = info
    if set(data) == set(KEYS):
        save("-probe", data)


if __name__ == "__main__":
    main(sys.argv[2:] or KEYS, int(sys.argv[1]))
