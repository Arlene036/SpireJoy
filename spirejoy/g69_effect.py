"""Measure immediate card-specific effects on the same observed menus after fitting.

The community data only specify which rows to print. Training cannot import this file.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from g26_eval import encode
from g27_graph import COEFS
from g57_context import soft
from g69_eval import file, read
from g69_panel import distribution
from v8_collect import digest


def summarize(runs, vocab, names):
    counts = {n: Counter() for n in names}
    total = Counter()
    err = 0.0
    for r in runs:
        for (_, _, offer, a, i), (j, _, _, z, edges, chosen) in zip(
            r["picks"], r["context57"], strict=True
        ):
            cards = np.array([k == 17 for k, _ in offer])
            if i != j or not cards.any() or not cards.size == len(z) == len(edges):
                raise ValueError("misaligned menu")
            raw = np.asarray(z)
            b = np.asarray(edges) @ COEFS["strong"]
            q = {k: distribution(raw, b * k, cards, 0.35) for k in (0, 1, 4)}
            p = q[1]
            error = max(abs(soft(np.array(chosen)) - p))
            err = max(err, float(error))
            if error > 5e-6 or not np.allclose(q[0][~cards], p[~cards], atol=1e-8):
                raise ValueError("projection mismatch")
            total.update(
                menus=1,
                active=int(np.ptp(b[cards]) > 1e-6),
                reorder=int(q[0][cards].argmax() != p[cards].argmax()),
                new_top=int(q[0].argmax() != p.argmax()),
                mass_moved=float(sum(abs(p - q[0])) / 2),
            )
            choices = [
                vocab[c][1].removesuffix("_CARD") if k == 17 else None for k, c in offer
            ]
            for name in sorted(set(choices).intersection(counts)):
                ids = np.array([n == name for n in choices])
                change = p[ids].sum() - q[0][ids].sum()
                counts[name].update(
                    offered=1,
                    taken=int(ids[a]),
                    any_edge=int(max(b[ids]) > 0),
                    helped=int(change > 1e-6),
                    hurt=int(change < -1e-6),
                    off=float(q[0][ids].sum()),
                    on=float(p[ids].sum()),
                    boost=float(q[4][ids].sum()),
                    change=float(change),
                )
    return {"counts": counts, "total": total, "max_error": err}


def main():
    ref = Path("results/graph15.json")
    names = json.loads(ref.read_text())["community"]
    vocab = load_vocab()
    out = {
        "source": digest(Path(__file__)),
        "actor_records": digest(file("full")),
        "names": digest(ref),
        "heroes": {h: summarize(rs, vocab, names[h]) for h, rs in read("full").items()},
    }
    Path("results/graph69-effect.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
