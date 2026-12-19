"""Post-fit attribution only. Classify every offer before looking at any named card."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g11_eval import wait_for
from g15_margin import threshold
from g15_model import signal
from g16_lifecycle import card_margins, short
from g18_collect import read
from g19_run import FOLDER, ROLES, TEST, relation, write
from kg_report import load_vocab


def barrier(index, selected, offers, mapped, z, u, weight):
    if selected in index:
        return "taken"
    within = [mapped.index(j) for j in index if j in mapped]
    if not within:
        return "unmapped"
    if selected not in mapped:
        return "skip" if offers[selected][0] == 18 else "outside"
    scores, power = z[mapped], u[mapped]
    # Optimistic envelope. A tie counts as a possible change.
    valid = [t for j in within if (t := threshold(scores, power, j)) is not None]
    if valid:
        return "within_double" if min(valid) <= weight else "beyond_double"
    if all(np.any((scores > scores[j]) & (power >= power[j])) for j in within):
        return "dominated"
    return "empty_interval"


def frontier(h, folder, panel, weight):
    graph_ids = graph()["targets"]
    vocab = load_vocab()
    out = defaultdict(Counter)
    for s in panel:
        path = folder / f"{h}-{s}.gz"
        wait_for(path)
        (g,) = read(path)
        for (_, _, offers, c, i), (idx, _, _, _, x, z) in zip(
            g["picks"], g["kg"], strict=True
        ):
            if i != idx or np.argmax(z) != c:
                raise ValueError("menu mismatch")
            names = defaultdict(list)
            mapped = []
            for j, (kind, v) in enumerate(offers):
                if kind == 17:
                    names[short(vocab[v][1])].append(j)
                    if str(v) in graph_ids:
                        mapped.append(j)
            u = signal(np.array(x))
            for name, actions in names.items():
                key = barrier(actions, c, offers, mapped, np.array(z), u, weight)
                out[name][key] += 1
    return out


if __name__ == "__main__":
    w = relation("guide")["lambda"]
    folder = FOLDER / "guide"
    stats = {}
    for h in ROLES:
        values = card_margins(h, folder, TEST, w)
        for name, row in frontier(h, folder, TEST, w).items():
            c = values[name]
            if sum(row.values()) != c["offered"] or row["taken"] != c["taken"]:
                raise ValueError("invalid offer denominator")
            c["frontier"] = dict(row)
        stats[h] = values
    write(Path("results/graph19-cards.json"), stats)
