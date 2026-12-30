"""Exploratory three-fold diagnostic on completed training forks. No policy updates."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g96_play import home
from g96_schedule import NEW
from v8_collect import digest

OUT = Path("results/graph96-targets.json")
KEYS = ("return", "joy", "win", "engine", "clear", "peak")
CANDIDATES = ("standard", "sharp", "linked", "uniform")


def teacher(fit, kind):
    if (
        kind not in CANDIDATES
        or len(fit) != 2
        or fit.shape[1] < 2
        or fit.shape[2] != 6
        or not np.isfinite(fit).all()
    ):
        raise ValueError("invalid paired targets")
    w, j, _, engine, _, _ = fit.mean(0).T
    if kind == "uniform":
        return np.ones_like(j) / len(j)
    if kind == "linked":
        j = (j + engine) / 2
    score = (w + j) / 2
    p = np.exp((score - score.max()) / (0.005 if kind == "sharp" else 0.015))
    return p / p.sum()


def validate(x):
    if x.shape[0] != 3:
        raise ValueError("exclude factual stream")
    all_folds = []
    for i in range(3):
        w, j, _, engine, _, clear = x[i].T
        outcome = np.column_stack([(w + j) / 2, j, w, engine, clear])
        fit = np.delete(x, i, axis=0)
        fold = []
        for kind in CANDIDATES:
            p = teacher(fit, kind)
            fold.append([*(p @ outcome), p.max()])
        all_folds.append(fold)
    return np.mean(all_folds, axis=0)


def group(batches, h, acts):
    samples = defaultdict(list)
    for b in batches:
        for m in b["outcomes"]:
            if m["hero"] != h or m["act"] not in acts:
                continue
            keep = np.array(m["kinds"]) == 17
            if keep.sum() < 2:
                continue
            x = np.asarray(m["values"], float).reshape(4, len(keep), 6)[1:, keep]
            samples[m["opening"]].append(validate(x))
    if not samples:
        raise ValueError("no complete cases")
    arr = np.array([np.mean(v, axis=0) for v in samples.values()])
    return {
        "openings": len(samples),
        "menus": sum(map(len, samples.values())),
        "standard": dict(zip(KEYS, arr[:, 0].mean(0).tolist(), strict=True)),
        "changes": {
            k: {
                name: paired(v)
                for name, v in zip(KEYS, (arr[:, i] - arr[:, 0]).T, strict=True)
            }
            for i, k in enumerate(CANDIDATES)
            if i
        },
    }


def main():
    data = {}
    for k in NEW:
        b = list(map(json.loads, (home(k) / "train.jsonl").read_text().splitlines()))[
            64:
        ]
        if len(b) != 64:
            raise ValueError("need full history")
        data[k] = {h: {str(i): group(b, h, [i]) for i in (1, 2, 3)} for h in HEROES}
    OUT.write_text(
        encode(
            {
                "source": digest(Path(__file__)),
                "logs": {k: digest(home(k) / "train.jsonl") for k in NEW},
                "data": data,
            }
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
