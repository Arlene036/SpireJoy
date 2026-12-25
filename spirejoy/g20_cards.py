"""Held-menu sensitivity to increases in the graph prior. No resimulation or fitting."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g15_model import signal
from g16_lifecycle import card_margins, short
from g19_cards import barrier
from g19_run import read
from g20_run import FOLDER, ROLES, TEST, relation, write
from kg_report import load_vocab


def increase(z, power, selected, indices, weight):
    """An extra weight at fixed logits. Mapped mass beats skip iff it did before."""
    if selected not in indices:
        return selected
    return indices[int(np.argmax(z[indices] + weight * power[indices]))]


def measure(h, weight):
    folder = FOLDER / "guide"
    vocab = load_vocab()
    targets = graph()["targets"]
    values = card_margins(h, folder, TEST, weight)
    breakdown = defaultdict(Counter)
    for s in TEST:
        (g,) = read(folder / f"{h}-{s}.gz")
        for p, (j, _, _, _, x, z) in zip(g["picks"], g["kg"], strict=True):
            _, _, opts, c, i = p
            if j != i or np.argmax(z) != c:
                raise ValueError("invalid action")
            rows = defaultdict(list)
            idx = []
            for a, (kind, v) in enumerate(opts):
                if kind == 17:
                    rows[short(vocab[v][1])].append(a)
                    if str(v) in targets:
                        idx.append(a)
            u = signal(np.array(x))
            z = np.array(z)
            alternate = increase(z, u, c, idx, weight)
            for name, choices in rows.items():
                reason = barrier(choices, c, opts, idx, z, u, weight)
                breakdown[name][reason] += 1
                values[name]["at_double"] += int(alternate in choices)
                values[name]["lost_at_double"] += int(
                    c in choices and alternate not in choices
                )
    for name, row in breakdown.items():
        v = values[name]
        if (
            sum(row.values()) != v["offered"]
            or row["taken"] != v["taken"]
            or v["at_double"] + v["lost_at_double"]
            > row["taken"] + row["within_double"]
        ):
            raise ValueError("inconsistent action sensitivity")
        v["frontier"] = dict(row)
    return values


if __name__ == "__main__":
    cells = json.loads(Path("results/graph20.json").read_text())["cells"]["guide"]
    data = {}
    for h in ROLES:
        d = data[h] = measure(h, relation("guide")["lambda"])
        for k, x in cells[h]["picks"].items():
            if x != [d[k]["taken"], d[k]["offered"]]:
                raise ValueError("unmatched frequencies")
        print(h, len(d), flush=True)
    write(Path("results/graph20-cards.json"), data)
