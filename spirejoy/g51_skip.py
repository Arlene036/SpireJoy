"""Does skipping actually lose on the terminal criterion? Fork a random menu per run."""

import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, STREAM, encode
from g51_clean import lock, policy, read
from g51_graph import probabilities
from g51_infer import BIN
from joyrm.settled30 import evaluate


def fork(r):
    p = policy("two51")[0]
    with TemporaryDirectory() as d:
        cmd = [
            BIN,
            p / "build.e2ew",
            p / "combat.e2ew",
            r["hero"],
            str(r["opening"]),
            "sweep",
            Path(d) / "rows",
            "--draft",
            p / "build.e2ew",
        ]
        env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
        env.update(
            SPIRE_TEMP47="0.45",
            SPIRE_RELATION=str(p / "edges.json"),
            SPIRE_STREAM=str(STREAM),
            VECLIB_MAXIMUM_THREADS="1",
        )
        g, *runs = map(
            json.loads, subprocess.check_output(cmd, env=env, timeout=180).splitlines()
        )
    if g["picks"] != r["picks"] or g["floor"] != r["floor"]:
        raise ValueError("different factual prefix")
    if not runs:
        if g["picks"]:
            raise ValueError("missed draft")
        return None
    i, act, _, _, n = runs[0]["fork"]
    if [a["fork"] for a in runs] != [
        [i, act, t, j, n] for t in range(3) for j in range(n)
    ]:
        raise ValueError("incomplete alternatives")
    pick = next(m for m in g["picks"] if m[-1] == i)
    a = pick[3]
    if any(g[k] != runs[a][k] for k in ("floor", "won", "bosses", "deck")) or any(
        "cap" in x for x in runs
    ):
        raise ValueError("not factual")
    skip = [j for j, (kind, _) in enumerate(pick[2]) if kind == 18]
    if len(skip) != 1 or n <= 1 or any(kind not in (17, 18) for kind, _ in pick[2]):
        return None
    s = skip[0]
    v = np.array([evaluate(x, full=True)["joy"] + int(x["won"]) for x in runs]).reshape(
        3, n
    )
    z = next(x[-1] for x in g["kg"] if x[0] == i)
    p = probabilities(np.asarray(z))
    candidates = np.arange(n) != s
    best = int(np.argmax(np.where(candidates, z, -np.inf)))
    return [
        n,
        p[s],
        int(a == s),
        v[:, s].mean() - v[:, best].mean(),
        int((v[:, s] > v[:, best] + 1.0e-8).all()),
        int((v[:, s] > v[:, candidates].max(1) + 1.0e-8).all()),
        int((v[:, s] < v[:, best] - 1.0e-8).all()),
        sum(x["won"] for x in runs),
    ]


def main(n):
    data = read("two51")
    result = {"lock": lock("two51")}
    with ProcessPoolExecutor(n) as pool:
        for h in HEROES:
            jobs = data[h][::4]
            a = np.asarray([x for x in pool.map(fork, jobs) if x is not None])
            rng = np.random.default_rng(510077)
            intervals = np.quantile(
                a[rng.integers(0, len(a), (5000, len(a))), 3].mean(1), [0.025, 0.975]
            )
            result[h] = {
                "roots": len(jobs),
                "menus": len(a),
                "suffixes": int(a[:, 0].sum() * 3),
                "mean_probability": float(a[:, 1].mean()),
                "skips": int(a[:, 2].sum()),
                "difference": [a[:, 3].mean(), *intervals],
                "beats_top": int(a[:, 4].sum()),
                "beats_all": int(a[:, 5].sum()),
                "below_top": int(a[:, 6].sum()),
                "wins": int(a[:, 7].sum()),
            }
            print(h, result[h], flush=True)
    Path("results/graph51-skip.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
