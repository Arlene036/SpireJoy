"""Post-training opportunity census across every offered reward card, including zero takes."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g8_collect import DATA, ROLES, TRAIN, read, verify, write
from g8_data import mix
from kg_report import load_vocab

DEST = Path("results/graph8-coverage.json")


def main():
    vocab = load_vocab()
    stats = {}
    for h in ROLES:
        rows = stats[h] = defaultdict(Counter)
        for s in TRAIN:
            g, *branches = read(DATA / f"{h}-{s}.gz")
            verify(g, branches)
            selected = branches[0]["fork"][0] if branches else None
            for p, q in zip(g["picks"], g["kg"], strict=True):
                i, _, _, _, x, z = q
                if len(z) < 2:
                    continue
                for vid in {v for kind, v in p[2] if kind == 17}:
                    card = vocab[vid][1].removesuffix("_CARD")
                    indices = [j for j, a in enumerate(p[2]) if a == [17, vid]]
                    supply = any(x[j][4] > 0 for j in indices)
                    chose = p[3] in indices
                    fork = i == selected
                    rows[card].update(
                        menus=1,
                        supply=int(supply),
                        sampled=int(chose),
                        greedy=int(np.argmax(z) in indices),
                        rare=int(max(mix(z)[indices]) < np.log(0.12)),
                        roots=int(fork),
                        suffixes=2 * len(indices) * int(fork),
                        taken_or_forked=int(chose or fork),
                    )
    write(DEST, stats)


if __name__ == "__main__":
    main()
