"""Evaluate fixed pair selection separately from policy and game outcomes."""

import json
from collections import Counter
from pathlib import Path
from shutil import copyfile

import numpy as np

from effect_rules import load_vocab
from v9_collect import PARENT, ROLES, read, weights
from v9_data import pairs
from v91_audit import card, tables
from v92_rank import MODEL, OUT, PREV, SOURCE, stable_pairs


def review(train, confirm):
    """All directions come from the first grid. Repeats are never used to fit."""
    if train.shape != confirm.shape:
        raise ValueError("unpaired grids")
    old = set(pairs(train, 0.8))
    kept = set(stable_pairs(train, 0.8))
    fresh = set(pairs(confirm, 0.8))
    out = Counter(menus=1)
    v = confirm @ np.array([0.2, 0.8])
    for i, j in old:
        label = "kept" if (i, j) in kept else "excluded"
        delta = float((v[:, i] - v[:, j]).mean())
        out[label] += 1
        direction = (
            "positive" if delta > 1e-10 else "negative" if delta < -1e-10 else "tie"
        )
        out[label + "_" + direction] += 1
        out[label + "_repeat_pass"] += int((i, j) in fresh)
    return out


def audit():
    a = tables(PREV / "train")
    b = tables(PREV / "confirm")
    vocab = load_vocab()
    result = {}
    for r in ROLES:
        count = Counter()
        compare = Counter()
        cards = {}
        for key, (grid, _) in a.items():
            who, s, i = key
            if who != r:
                continue
            if key in b:
                compare.update(review(grid, b[key][0]))
            g = read(PREV / "census" / f"{r}-{s}.gz")[0]
            options = next(o for _, _, o, _, index in g["picks"] if index == i)
            for tag, fn in [("original", pairs), ("stable", stable_pairs)]:
                comparisons = fn(grid, 0.8)
                count[tag] += len(comparisons)
                count[tag + "_menus"] += int(bool(comparisons))
                for side, (kind, k) in enumerate(options):
                    if kind != 17:
                        continue
                    name = card(vocab, k)
                    c = cards.setdefault(name, Counter())
                    c[tag + "_positive"] += sum(x == side for x, _ in comparisons)
                    c[tag + "_negative"] += sum(y == side for _, y in comparisons)
        result[r] = {"training": count, "recheck": compare, "options": cards}
    if sum(x["recheck"]["menus"] for x in result.values()) != 12:
        raise ValueError("missing validation menus")
    summary = json.loads((MODEL / "summary.json").read_text())
    if (
        sum(x["training"]["stable"] for x in result.values())
        != summary["ranking"]["pairs"]
    ):
        raise ValueError("pair count mismatch")
    return result


def report():
    import torch

    from v8_model import read_policy
    from v9_diagnose import diagnostics, save

    torch.set_num_threads(2)
    output = Path("results")
    metrics = audit()
    (output / "v92-rank.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n"
    )
    print(
        [
            (r, v["training"], v["recheck"], v["options"].get("MASTER_PLANNER"))
            for r, v in metrics.items()
        ],
        flush=True,
    )
    refs = {"V8-B": PARENT, "V9": SOURCE, "V9.1": PREV / "V9", "V9.2": MODEL}
    nets = {k: read_policy(weights(d)[0])[0] for k, d in refs.items()}
    vocab = load_vocab()
    save("v92-margins.csv", [row for r in ROLES for row in diagnostics(r, vocab, nets)])
    if (OUT / "evaluated").exists():
        for name in ("paired.csv", "paired.json", "menus.json", "menus-v8.json"):
            copyfile(OUT / name, output / ("v92-" + name))
        copyfile(MODEL / "summary.json", output / "v92-training.json")


if __name__ == "__main__":
    report()
