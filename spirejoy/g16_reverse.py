"""Real rollouts with a matching prior and a reverse prior jump at update zero."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g6_run import graph
from g8_data import mix, views
from g9_data import await_path
from g15_data import payment
from g15_model import signal
from g16_aligned import FOLDER, ROLES, TRAIN, WEIGHT, digest, plan, write
from g16_collect import read
from g16_conflict import change, ppo, summarize
from joyrm.joy17 import Joy17RewardModel

GRID = (0.0, 1.0, 3.5, 5.0, 7.0)


def sample():
    check = json.loads((FOLDER / "plan.json").read_text())
    if check != plan():
        raise ValueError("changed initial sampler")
    judge = Joy17RewardModel()
    hashes = {}
    scores = {k: [] for k in GRID}
    rng = np.random.default_rng(316)
    audit = {}
    for h in ROLES:
        log = audit[h] = Counter()
        pay = []
        rows = {k: [] for k in GRID}
        for i, s in enumerate(TRAIN):
            tag = f"{h}-{s}"
            path = FOLDER / (tag + ".gz")
            await_path(path, True)
            b = path.with_suffix(".bin")
            hashes[tag] = [digest(path), digest(b)]
            (game,) = read(path)
            pay.append(payment(game, judge)[-1])
            views(game, h, s, b, log)
            log.update(games=1, wins=int(game["won"]))
            for p, (_, _, _, z, x, actual) in zip(
                game["picks"], game["kg"], strict=True
            ):
                if len(z) < 2:
                    continue
                m = np.array(
                    [k == 17 and str(v) in graph()["targets"] for k, v in p[2]]
                )
                z = np.array(z)
                a = p[3]
                g = signal(np.asarray(x))
                _, old, _ = change(z, g, m, WEIGHT)
                np.testing.assert_allclose(old, np.exp(mix(actual)), atol=2e-6, rtol=0)
                for w in GRID:
                    _, new, d = change(z, g, m, w)
                    rows[w].append(
                        (i, new[a] / old[a], d[a] / old[a], 0.5 * abs(new - old).sum())
                    )
        order = np.array(
            [np.arange(len(pay)), *[rng.permutation(len(pay)) for _ in range(5000)]]
        )
        for w in GRID:
            scores[w].append(ppo(np.array(rows[w]), np.array(pay), order))
    await_path(FOLDER / "records.json", True)
    if hashes != json.loads((FOLDER / "records.json").read_text()):
        raise ValueError("changed rollouts")
    output = {}
    for w, arms in scores.items():
        result = {}
        for k in arms[0]:
            value = sum(x[k] for x in arms)
            result[k] = summarize(value) if k in ("unclipped", "clipped") else value
        if w == WEIGHT:
            if result["outside"] or result["changed_prob"]:
                raise ValueError("sampler mismatch at fixed weight")
            for arm in arms:
                np.testing.assert_allclose(
                    arm["clipped"], arm["unclipped"], atol=1e-12, rtol=0
                )
        output[str(w)] = result
        print(w, result["outside"], result["clipped"], flush=True)
    write(
        Path("results/graph16-reverse.json"),
        {"plan": check, "sampling": audit, "update": output},
    )


if __name__ == "__main__":
    sample()
