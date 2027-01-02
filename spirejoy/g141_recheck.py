"""Reroll all held menus with a robust challenger using eight unseen action streams."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g140_bank as bank
from g26_eval import encode
from g53_screen import execute
from g55_bank import offset
from v8_collect import digest


def repeat(job):
    import g140_train as fit

    (part, h, s, act, sha), j, old, models, orig, rivals = job
    if part != "hold":
        raise ValueError("unexpected train case")
    c, e = bank.prev.settings("guard", h, s, False)
    e.update(
        SPIRE_STREAM=str(bank.census.STREAM if sha else bank.STREAM), SPIRE_TRAIL54="1"
    )
    if sha:
        path = bank.census.path((part, h, s))
        if digest(path) != sha:
            raise ValueError("changed start")
        g = bank.read(path)["game"]
    else:
        g = json.loads(execute(c, e).stdout)
    trace = g["trace54"]
    kind, _, n = trace[j]
    idx = offset(g, j, kind != 10)
    probe = next((p for p in g["probes51"] if p[0] == j), None)
    with patch.object(bank.fork.fork, "REPS", 12):
        menu, arms = bank.fork.sweep(c, e, trace[:j], kind, n, idx, g, probe)
    if menu["act"] != act or menu["caps"] or len(arms) != 12 * n:
        raise ValueError("invalid sweep")
    chunks = [fit.outcomes(menu["values"][k : k + 4]) for k in (0, 4, 8)]
    vals = {key: np.concatenate([v[key] for v in chunks]) for key in chunks[0]}
    if not np.array_equal(vals["full"][:4], old):
        raise ValueError("could not reproduce original streams")
    a = rivals[old.mean(0)[rivals].argmax()]
    choices = {**models, "alternative": a}
    stats = {}
    for field in ("full", "quality", "clear", "passed", "win"):
        q = vals[field][4:].mean(0)
        for key, z in choices.items():
            stats[key + "_" + field] = float(q[z] - q[orig])
    stats["discovery"] = float(old.mean(0)[a] - old.mean(0)[orig])
    stats["retained"] = int(stats["alternative_full"] > 0.05)
    stats["reversed"] = int(stats["alternative_full"] < -0.05)
    return h, {1: "play", 2: "prompt", 10: "draft"}[kind], s, n, stats


def main():
    import torch

    import g138_model as model
    import g140_train as fit
    import g141_play as play
    from g134_diagnostics import aggregate
    from g141_diagnostics import predict
    from g141_rank import pairs

    torch.set_num_threads(1)
    models = {k: model.read(play.folder(play.ARMS[k])) for k in play.NAMES}
    rows, _ = fit.load("hold", models["guard"][0])
    predict(models, rows)
    jobs = {(j[1], j[2], j[3]): j for j in bank.jobs("hold")}
    todo = []
    for t in rows:
        a = int(t["p"].argmax())
        ii, jj = pairs(t["full"]).T
        rivals = ii[jj == a]
        if len(rivals):
            opt = {k: int(t["dist"][k].argmax()) for k in ("control", "joint", "bare")}
            todo.append(
                (
                    jobs[t["hero"], t["opening"], t["tag"]],
                    t["index"],
                    t["full"],
                    opt,
                    a,
                    rivals,
                )
            )
    expected = json.loads(Path("results/graph141-diagnostics.json").read_text())[
        "hold"
    ]["groups"]
    if len(todo) != sum(g["pressure"]["challenge"] for g in expected.values()):
        raise ValueError("sample mismatch")
    with ProcessPoolExecutor(5) as pool:
        data = list(pool.map(repeat, todo))
    report = {
        "streams": [5, 12],
        "actors": {k: play.stamp(k) for k in play.NAMES},
        "groups": {},
    }
    for hero in ("all", "Ironclad", "Silent"):
        for family in ("draft", "play", "prompt"):
            sample = [
                (s, n, v)
                for h, r, s, n, v in data
                if (h == hero or hero == "all") and r == family
            ]
            out = aggregate([(s, v) for s, n, v in sample])
            out["branches"] = sum(n * 8 for s, n, v in sample)
            out["retained"] = sum(v["retained"] for s, n, v in sample)
            out["reversed"] = sum(v["reversed"] for s, n, v in sample)
            report["groups"][hero + "/" + family] = out
            print(
                hero,
                family,
                out["menus"],
                out["retained"],
                out["reversed"],
                out["stats"]["alternative_full"],
            )
    report["source"] = {
        str(p): digest(Path(p))
        for p in [
            bank.mark("hold"),
            "g141_recheck.py",
            "g141_diagnostics.py",
            "g140_bank.py",
            "g136_bank.py",
            "g140_train.py",
            "results/graph141-diagnostics.json",
            "g134_diagnostics.py",
        ]
    }
    Path("results/graph141-recheck.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
