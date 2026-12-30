"""Can the first legal choice rescue a natural act-two loss? Offline only."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    from g57_uid import install

    install()

import numpy as np

from g26_eval import encode
from g53_screen import execute
from g65_panel import paired
from g93_eval import file, read
from g93_play import BASE, settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest

REPS = 4
FIELDS = ("clear", "pass2", "win", "joy")


def held_scores(y, a):
    """Choose on two new streams, evaluate on the third. Average ties, then folds."""
    if (
        y.ndim != 3
        or y.shape[0] != REPS - 1
        or y.shape[-1] != len(FIELDS)
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid held streams")
    estimates = []
    for t, r in enumerate(y):
        scores = np.delete(y[:, :, 0], t, axis=0).mean(0)
        estimates.append(r[scores == scores.max()].mean(0))
    return np.array([y[:, a].mean(0), y.mean((0, 1)), np.mean(estimates, axis=0)])


def outcome(g, f):
    return [
        int(g["bosses"][str(f)]["cleared"]),
        int(
            any(
                b["act"] == 2 and b["room"] == "boss" and b["cleared"]
                for b in g["bosses"].values()
            )
        ),
        int(g["won"]),
        evaluate(g, full=True)["joy"],
    ]


def inspect(k, r):
    h, s = r["hero"], r["opening"]
    c, e = settings(k, h, s)
    e["SPIRE_TRAIL54"] = "1"
    proc = execute(c, e)
    g = json.loads(proc.stdout)
    steps = [
        x
        for x in map(json.loads, proc.stderr.splitlines())
        if isinstance(x, list) and len(x) == 4
    ]
    if sha256(encode(steps).encode()).hexdigest() != r["trace54"] or any(
        r[t] != g[t] for t in ("picks", "floor", "won")
    ):
        raise ValueError("different factual trajectory")
    f = len(g["bosses"]) - 1
    battle = g["bosses"][str(f)]
    if battle["act"] != 2 or battle["cleared"]:
        return {"status": "outside"}
    p = next(
        (x for x in g["probes51"] if x[1] == f and g["trace54"][x[0]][2] > 1), None
    )
    if p is None:
        return {"status": "no_menu"}
    j, _, _, kind, act, *_ = p
    dtype, a, n = g["trace54"][j]
    if dtype != kind or act != 2:
        raise ValueError("wrong decision")
    c, e = settings(k, h, s, False)
    e.update(SPIRE_TRAIL54="1", SPIRE_FORK53=str(dtype), SPIRE_REPS53=str(REPS))
    with TemporaryDirectory() as d:
        c[5:7] = ["sweep", Path(d) / "fork", str(j)]
        b, *arms = map(json.loads, execute(c, e).stdout.splitlines())
    if (
        b["trace54"] != g["trace54"]
        or [x["fork"] for x in arms]
        != [[j, act, u, i, n] for u in range(REPS) for i in range(n)]
        or any(arms[a][t] != g[t] for t in ("deck", "won", "floor", "bosses"))
        or any(
            x["practice"]
            or x["retry"]
            or x["restart62"]
            or any(x["bosses"][str(i)] != g["bosses"][str(i)] for i in range(f))
            for x in arms
        )
    ):
        raise ValueError("incorrect matched arms")
    if any("cap" in x for x in arms):
        return {"status": "censored", "n": n}
    y = np.asarray([outcome(x, f) for x in arms]).reshape(REPS, n, -1)
    if y[0, a, 0]:
        raise ValueError("not a loss")
    return {
        "status": "valid",
        "room": battle["room"],
        "n": n,
        "saved": int(y[0, :, 0].max()),
        "alternate_pass2": int(y[0, :, 1].max()),
        "held": held_scores(y[1:], a).tolist(),
    }


def summarize(rows):
    valid = [r for r in rows if r["status"] == "valid"]
    result = {
        "status": dict(Counter(x["status"] for x in rows)),
        "actions": sum(x["n"] for x in valid),
        "factual_saves": sum(x["saved"] for x in valid),
        "factual_pass2": sum(x["alternate_pass2"] for x in valid),
        "rooms": dict(Counter(x["room"] for x in valid)),
    }
    if len(valid) >= 2:
        y = np.stack([x["held"] for x in valid])
        result["held"] = {
            k: {
                **dict(
                    zip(
                        ("original", "uniform", "selected"),
                        y[:, :, i].mean(0).tolist(),
                        strict=True,
                    )
                ),
                "difference": paired(y[:, 2, i] - y[:, 0, i]),
                "vs_uniform": paired(y[:, 2, i] - y[:, 1, i]),
            }
            for i, k in enumerate(FIELDS)
        }
    return result


def main(k, n):
    by = read(k)
    header = {
        "source": digest(Path(__file__)),
        "data": digest(file(k)),
        "actor": stamp(k),
        "reps": REPS,
    }
    heroes = {}
    for h, rs in by.items():
        failed = [r for r in rs if r["act1"] and not r["act2"]]
        targets = [r for r in failed if not r["cap"]]
        path = BASE / (k + h + ".rescue")
        rows = []
        if path.exists():
            first, *rows = map(json.loads, path.read_text().splitlines())
            if first != header or len(rows) > len(targets):
                raise ValueError("changed receipts")
        with path.open("a") as out, ThreadPoolExecutor(n) as pool:
            if not out.tell():
                print(encode(header), file=out, flush=True)
            for record in pool.map(lambda r: inspect(k, r), targets[len(rows) :]):
                print(encode(record), file=out, flush=True)
                rows.append(record)
                if len(rows) % 10 == 0:
                    print(k, h, len(rows), len(targets), flush=True)
        heroes[h] = {
            "failed": len(failed),
            "caps": len(failed) - len(targets),
            **summarize(rows),
        }
    Path(f"results/graph93-{k}-rescue.json").write_text(
        encode(dict(header, heroes=heroes)) + "\n"
    )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
