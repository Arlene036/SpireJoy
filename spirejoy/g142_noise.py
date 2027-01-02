"""Do independently repeated continuation streams resolve the same card preferences?"""

import json
from pathlib import Path

import numpy as np
import torch

import g142_gate as gate
import g142_train as fit
from g26_eval import HEROES, encode
from g134_diagnostics import aggregate
from v8_collect import digest


def contrast(row):
    mask = row["cards"]
    x, y = [row[k][mask] for k in ("original", "discount")]
    bonus = row["edge"][mask] @ gate.W
    i, j = np.triu_indices(len(x), 1)
    signal = np.abs(bonus[i] - bonus[j]) > 1e-6
    d1 = x[i] - x[j]
    d2 = y[i] - y[j]
    sign = np.sign(bonus[i] - bonus[j])
    # Only the first block decides which pairs are considered large.
    return signal, d1, d2, sign


def analyze(rows):
    pairs = []
    strong = []
    menus = 0
    maxima = []
    for r in rows:
        s = r["key"][1]
        signal, first, second, orientation = contrast(r)
        if not signal.any():
            continue
        menus += 1
        effect = orientation[signal]
        a, b = first[signal], second[signal]
        pairs.append((s, {"early": np.mean(a * effect), "later": np.mean(b * effect)}))
        mask = np.abs(a) > 0.05
        if mask.any():
            strong.append(
                (
                    s,
                    {
                        "matched": np.mean(a[mask] * b[mask] > 0),
                        "confirmed": np.mean(np.sign(a[mask]) * b[mask] > 0.05),
                        "first": np.mean(np.abs(a[mask])),
                        "second": np.mean(np.sign(a[mask]) * b[mask]),
                    },
                )
            )
        x, y = (r[k][r["cards"]] for k in ("original", "discount"))
        if np.sum(x == max(x)) == np.sum(y == max(y)) == 1:
            maxima.append(
                (s, {"match": int(x.argmax() == y.argmax()), "random": 1.0 / len(x)})
            )
    return {
        "menus": menus,
        "all": aggregate(pairs),
        "strong": aggregate(strong),
        "maxima": aggregate(maxima),
    }


def main():
    torch.set_num_threads(1)
    settings = json.loads(fit.OUT.read_text())
    if settings["inputs"] != fit.origin():
        raise ValueError("bad origin")
    rows, counts, _ = fit.panel("train", fit.additional())
    if counts != settings["coverage"]:
        raise ValueError("cohort shift")
    stats = {h: analyze([r for r in rows if r["key"][0] == h]) for h in HEROES}
    doc = {
        "source": {
            str(p): digest(Path(p))
            for p in [
                fit.OUT,
                "g142_noise.py",
                "g142_gate.py",
                "g134_diagnostics.py",
                "g65_panel.py",
            ]
        },
        "heroes": stats,
    }
    Path("results/graph142-noise.json").write_text(encode(doc) + "\n")
    for h, v in stats.items():
        print(h, v["strong"], v["maxima"])


if __name__ == "__main__":
    main()
