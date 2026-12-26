"""Evaluation only. Compare each option with skipping at the exact same menu."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g45_train import bias
from g46_diagnose import preference
from g46_fixed import corrected
from g46_train import paired


def relative(row):
    k = row["cls_kind"]
    skip = k == 18
    if skip.sum() != 1:
        return
    g = bias(row)
    q0, q1 = (preference(row, x, True).mean(0) for x in ("old", "new"))
    j0, j1 = (row[x][4:, :, 1].mean(0) for x in ("old", "new"))
    for i in np.flatnonzero(k == 17):
        yield i, np.array([g[i], *[x[i] - x[skip][0] for x in (q0, q1, j0, j1)]])


def summary(items):
    x = np.asarray(items)
    return {
        "n": len(x),
        "mean": x.mean(0).tolist(),
        "q_change": interval(x[:, 2] - x[:, 1]) if len(x) >= 5 else None,
        "joy_change": interval(x[:, 4] - x[:, 3]) if len(x) >= 5 else None,
    }


def audit(rows, vocab):
    groups = defaultdict(list)
    entries = defaultdict(list)
    panels = 0
    for row, old, new in zip(
        rows, corrected(rows, "original"), corrected(rows, "swap"), strict=True
    ):
        per_menu = defaultdict(list)
        cards = defaultdict(list)
        for i, v in relative(row):
            name = vocab[int(row["cat"][row["cls_tok"][i], 17])][1].removesuffix(
                "_CARD"
            )
            scores = [*v, prob(old)[i], prob(new)[i]]
            cards[name].append(scores)
            per_menu["all"].append(scores)
            per_menu["positive" if v[0] > 1e-7 else "zero_or_negative"].append(scores)
        panels += int(bool(cards))
        for key, vs in cards.items():
            value = np.mean(vs, axis=0)
            value[5:] *= len(vs)
            entries[key].append(value)
        for group, vs in per_menu.items():
            groups[group].append(np.mean(vs, axis=0))
    return {
        "menus": panels,
        "by_graph": {k: summary(x) for k, x in groups.items()},
        "by_option": {k: summary(x) for k, x in entries.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, _ = paired("panel")
    result = {
        h: audit([r for r in rows if r["hero"] == h], load_vocab()) for h in HEROES
    }
    result["columns"] = [
        "graph",
        "q_old_minus_skip",
        "q_new_minus_skip",
        "joy_old_minus_skip",
        "joy_new_minus_skip",
        "old_probability",
        "new_probability",
    ]
    Path("results/graph46-opportunity.json").write_text(encode(result) + "\n")
