"""Independent inference on public tokens and unchanged-parent regression."""

import json
from collections import defaultdict
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from g26_eval import HEROES, encode
from g44_fixed import predict
from g45_fixed import infer
from g46_fixed import corrected
from g47_fixed import policies
from g47_play import collect as old
from g48_data import OUT
from g48_features import menu, option
from g48_play import ARMS, collect, policy
from v9_data import decode


@cache
def params(key):
    w = json.loads((OUT / key / "model.json").read_text())
    return [np.array(w[k], np.float32) for k in ("w", "b", "out")]


def score(key, x):
    w, b, v = params(key)
    a = np.array(x, np.float32) @ w.T + b
    return (a / (1 + np.exp(-a.clip(-80, 80)))) @ v


def gate(r, z):
    take = r["cls_kind"] == 17
    skip = r["cls_kind"] == 18
    if skip.sum() != 1 or not take.any():
        return z
    x, _ = menu(r, z)
    shift = score("accept", x).clip(-4, 4)
    out = z.copy()
    out[take] += shift
    active = take | skip
    if not active.all():
        out[active] += np.logaddexp.reduce(z[active]) - np.logaddexp.reduce(out[active])
    return out


def check(name):
    prev, horizon, route, accept, gain, temp = ARMS[name]
    groups = defaultdict(list)
    with TemporaryDirectory() as tmp:
        for h in HEROES:
            for i in range(5):
                p = Path(tmp) / "tokens"
                data = collect(name, h, 138010000 + i, 1181, save=p)
                if data != collect(name, h, 138010000 + i, 1181):
                    raise ValueError("different trace")
                r, g, c, _, steps = data
                if name == "parent48":
                    before = old(prev, h, 138010000 + i, 1181)
                    if (r, g, c, steps) != (before[0], before[1], before[2], before[4]):
                        raise ValueError("parent changed")
                edges = {j: e for j, _, _, _, e, _ in g["kg"]}
                for row in decode(p):
                    if row["n_classes"] < 2:
                        continue
                    dtype = row["dtype"]
                    if dtype == 10:
                        row["edge"] = edges[row["index"]]
                        groups["draft"].append(row)
                    elif dtype == 1:
                        groups["boss" if steps[row["index"]][2] else "turn"].append(row)
                    elif dtype in (9, 15):
                        groups["build"].append(row)
    by = {}
    for kind, rows in groups.items():
        pred = predict(rows, policy(name)[{"build": 0, "draft": 1}.get(kind, 2)])
        for r, z in zip(rows, pred, strict=True):
            r["baseline"] = z.astype(np.float32)
        if kind == "draft":
            key = {None: "rank47", 0.0: "carryOff47", 4.0: "carryHeavy47"}[gain]
            pred = policies(rows, [key])[key]
            if accept:
                pred = [gate(r, z) for r, z in zip(rows, pred, strict=True)]
        else:
            part = "build" if route else None
            if kind != "build":
                part = horizon
                pred = corrected(rows, "tactical")
                if kind == "boss":
                    for r, z in zip(rows, pred, strict=True):
                        r["baseline"] = z.astype(np.float32)
                    pred = infer(rows, (OUT.parent / "g47/boss").resolve())
            if part:
                pred = [
                    z + score(part, option({**r, "logits": z}))
                    for r, z in zip(rows, pred, strict=True)
                ]
        divisor = temp if kind in ("boss", "turn") else 1.0
        error = max(
            np.max(abs(r["logits"] - z / divisor))
            for r, z in zip(rows, pred, strict=True)
        )
        if not np.isfinite(error) or error > 5e-4:
            raise ValueError((name, kind, error))
        by[kind] = {"n": len(rows), "error": float(error)}
    return by


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {}
    for name in ("parent48", "joint48", "heavy48", "off48", "cold48", "near48"):
        results[name] = check(name)
        print(name, results[name], flush=True)
    Path("results/graph48-check.json").write_text(encode(results) + "\n")
