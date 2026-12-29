"""How much of the terminal advantage is informative at actual draft forks?

Diagnostic only. At each menu, use three continuation streams to choose the
best-looking option, crediting all ties equally. Score it on the fourth stream
against a uniform legal choice. Rotate through all four held streams.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g83_policy import RESTORED
from g90_play import KEYS, PRE, home
from g90_report import rows
from v8_collect import digest

FIELDS = ("win", "joy", "joint", "acts", "engine", "local")


def estimate(values):
    x = np.asarray(values, dtype=float)
    if (
        x.ndim != 3
        or x.shape[0] != 4
        or x.shape[2] != 6
        or x.shape[1] < 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("need four complete streams")
    y = x[:, :, [0, 1, 2, 2, 3, 5]].copy()
    y[:, :, 2] = (x[:, :, 0] + x[:, :, 1]) / 2
    train = (y.sum(0) - y) / 3
    best = np.isclose(train, train.max(1, keepdims=True), rtol=0, atol=1e-10)
    weight = best / best.sum(1, keepdims=True) - 1 / x.shape[1]
    test = np.einsum("rak,ram->km", weight, y) / 4
    fitted = np.einsum("rak,rak->k", weight, train) / 4
    return test, fitted


def analyze(batches, hero):
    tests = []
    tally = Counter()
    phases = {}
    for batch in batches:
        for name, c in batch["forks"].items():
            h, k = name.split("/")
            if h == hero:
                phases.setdefault(
                    "restored" if k in RESTORED else "fresh", Counter()
                ).update(c)
        group = []
        for r in batch["outcomes"]:
            if r["hero"] != hero:
                continue
            x = np.asarray(r["values"]).reshape(4, r["options"], 6)
            y = x.mean(0)
            w, j, l = y[:, 0], y[:, 1], y[:, 5]
            a, b = np.triu_indices(len(w), 1)
            dj, dl = j[a] - j[b], l[a] - l[b]
            distinct = (abs(dj) > 1e-8) & (abs(dl) > 1e-8)
            tally.update(
                menus=1,
                options=len(y),
                wins=int(x[:, :, 0].sum()),
                variable_win=int(np.ptp(w) > 1e-8),
                variable_joy=int(np.ptp(j) > 1e-8),
                variable_local=int(np.ptp(l) > 1e-8),
                opposing=int(((dj * dl < 0) & distinct).sum()),
                comparable=int(distinct.sum()),
            )
            held, fit = estimate(x)
            group.append(np.column_stack([held, fit]))
        if group:
            tests.append(np.mean(group, axis=0))
    arr = np.stack(tests)
    return {
        "by_start": phases,
        "draft": tally,
        "batches": len(tests),
        "cross_fit": {
            k: {t: paired(arr[:, i, j]) for j, t in enumerate((*FIELDS, "fitted"))}
            for i, k in enumerate(FIELDS)
        },
    }


def main():
    result = {"source": digest(Path(__file__)), "actors": {}}
    for k in KEYS:
        batches = rows(k)[PRE:]
        result["actors"][k] = {
            "log": digest(home(k) / "train.jsonl"),
            "heroes": {h: analyze(batches, h) for h in HEROES},
        }
    Path("results/graph90-credit.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
