"""Post-test full-coverage skip checks. Stratify by act at decision time."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, STREAM, encode
from g53_screen import execute
from g55_bank import FIELDS, offset, pay
from g56_policy import path, setup
from g57_context import soft
from g58_eval import file, read, settings
from g58_panel import PANEL, REPS, loc, tasks
from v8_collect import digest


def location(task):
    h, s, _ = task
    with np.load(loc(task)) as row:
        j = row["index"].item()
        a = row["a"].item()
        z = row["logits"]
    cmd, e = setup(path("wide", 64), h, s, STREAM, "guard")
    g = json.loads(execute(cmd, e).stdout)
    (item,) = [p for p in g["picks"] if p[-1] == j]
    (v,) = [p[-1] for p in g["kg"] if p[0] == j]
    if a != item[3] or not np.allclose(z, v, atol=1e-5):
        raise ValueError("missing panel action")
    return h, item[0], int(j == g["picks"][0][-1])


def job(task):
    k, h, r, entry = task
    act, _, options, taken, j = entry
    n = len(options)
    cmd, e = settings(k, h, r["opening"], False)
    e.update(SPIRE_FORK53="10", SPIRE_REPS53=str(REPS), SPIRE_TRAIL54="1")
    with TemporaryDirectory() as tmp:
        cmd[5:7] = ["sweep", Path(tmp) / "p", str(j)]
        g, *branches = map(json.loads, execute(cmd, e).stdout.splitlines())
    if (
        any(g[k] != r[k] for k in ("floor", "picks", "won"))
        or any(branches[taken][k] != g[k] for k in ("deck", "bosses", "won"))
        or [a["fork"] for a in branches]
        != [[j, act, u, a, n] for u in range(REPS) for a in range(n)]
        or any("cap" in a or a["retry"] or a["practice"] for a in branches)
    ):
        raise ValueError("unmatched or censored branch")
    ((_, cards, _, _, _, z),) = [x for x in g["kg"] if x[0] == j]
    skip = np.array([x[0] == 18 for x in options])
    start = offset(g, j, False)
    future = np.array([pay(a, start) for a in branches]).reshape(REPS, n, -1).mean(0)
    take = soft(np.array(z)[~skip])
    delta = future[skip][0] - take @ future[~skip]
    return np.r_[
        len(cards), soft(np.array(z))[skip][0], int(skip[taken]), len(branches), delta
    ]


def by_act(rows, act):
    for r in rows:
        for x in r["picks"]:
            kinds = {k for k, i in x[2]}
            if x[0] == act and kinds == {17, 18} and sum(k == 18 for k, i in x[2]) == 1:
                yield r, x
                break


def main(n):
    from g52_audit import ci

    report = {
        "files": {},
        "panel": digest(PANEL / "complete.json"),
    }

    with ProcessPoolExecutor(n) as pool:
        panels = [t for t in tasks() if t[-1] == "draft" and loc(t).exists()]
        locations = list(pool.map(location, panels))
        report["locations"] = Counter(
            f"{h}_act{act}_first{f}" for h, act, f in locations
        )
        print(report["locations"], flush=True)
        for k in ("full", "private", "flat", "course"):
            data = read(k)
            report["files"][k] = digest(file(k))
            report[k] = {}
            for h in HEROES:
                report[k][h] = {}
                for act in (1, 2):
                    jobs = [(k, h, r, m) for r, m in list(by_act(data[h], act))[:64]]
                    x = np.array(list(pool.map(job, jobs)))
                    report[k][h][act] = {
                        "n": len(x),
                        "slots": x[:, 0].mean(),
                        "p_skip": x[:, 1].mean(),
                        "skips": int(x[:, 2].sum()),
                        "arms": int(x[:, 3].sum()),
                        "delta": {
                            k: ci(v) for k, v in zip(FIELDS, x[:, 4:].T, strict=True)
                        },
                    }
                    print(
                        k, h, act, len(x), report[k][h][act]["delta"]["joy"], flush=True
                    )
    Path("results/graph58-skip.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
