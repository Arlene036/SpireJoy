"""Decompose the no-query lead and query effect on the same four-option menus."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g9_collect import OUT, ROLES, write
from kg_panel import fixed
from kg_report import load_vocab

PAIRS = {
    "wide": "off",
    "balanced": "balanced_off",
    "double": "balanced_off",
    "strong": "strong_off",
    "misplaced": "balanced_off",
}
DEST = Path("results/graph9-gaps.json")


def analyze(batch, names, base, on):
    if (
        base.shape != on.shape
        or base.shape != (len(batch), 4)
        or not np.isfinite([base, on]).all()
    ):
        raise ValueError("incompatible logits")
    rows = defaultdict(Counter)
    cards = defaultdict(Counter)
    for (h, options), a, b in zip(batch, base, on, strict=True):
        v, w = int(np.argmax(a)), int(np.argmax(b))
        gap = float(np.max(a) - np.partition(a, -2)[-2])
        group = ("lt1", "lt3", "ge3")[int(gap >= 1) + int(gap >= 3)]
        rows[group].update(
            n=1, changed=int(w != v), swap=int(v != w and v < 3 and w < 3)
        )
        offered = defaultdict(list)
        for i, (kind, vid) in enumerate(options):
            if kind == 17:
                offered[names[vid][1].removesuffix("_CARD")].append(i)
        for name, indices in offered.items():
            old = float(a[v] - max(a[indices]))
            new = float(b[w] - max(b[indices]))
            cards[name].update(
                n=1,
                off=int(v in indices),
                on=int(w in indices),
                closer=int(old - new > 1e-4),
                further=int(new - old > 1e-4),
                sum_off_gap=old,
                sum_on_gap=new,
            )
    return {"groups": rows, "cards": cards}


def main():
    states = [(h, r["opts"]) for h, _, _, r, _, _ in fixed()]
    report = {}
    vocab = load_vocab()
    with np.load(OUT / "fixed.npz") as table:
        for h in ROLES:
            ix = [i for i, (role, _) in enumerate(states) if role == h]
            menu = [states[i] for i in ix]
            report[h] = {
                k: analyze(menu, vocab, table[ref][ix], table[k][ix])
                for k, ref in PAIRS.items()
            }
            print(h, report[h]["strong"]["groups"])
    write(DEST, report)


if __name__ == "__main__":
    main()
