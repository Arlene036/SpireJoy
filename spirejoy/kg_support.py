"""Post-fit only. How often could a larger positive graph scale recover a card?"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from effect_rules import load_vocab
from kg_report import RANKED_FILE
from kg_run import EVAL, ROLES, check, read, write


def rank_probe(z, k, i):
    """Intersect all half-lines z_i + w k_i >= z_j + w k_j. Ignore ties."""
    stats = Counter(
        offers=1, reached=int(k[i] > 0), top=int(k[i] == max(k) and k[i] > 0)
    )
    low, high = 0.0, float("inf")
    for j in range(len(z)):
        if j == i:
            continue
        delta, gap = k[i] - k[j], z[j] - z[i]
        if delta > 0:
            low = max(low, gap / delta)
        elif delta < 0:
            high = min(high, gap / delta)
        elif gap >= 0:
            high = 0.0
    stats["possible"] = int(low < high)
    for u in (0, 1, 2, 3, 4):
        stats[f"at{u}"] = int(np.argmax(np.asarray(z) + u * np.asarray(k)) == i)
    return stats


def run():
    v = load_vocab()
    report = json.loads(RANKED_FILE.read_text())
    table = {}
    for label in ("plain0", "guided1", "strong2", "ranked3"):
        src = check(label[:-1], int(label[-1]), False)
        table[label] = {}
        for h in ROLES:
            stats = defaultdict(Counter)
            for s in EVAL:
                (g,) = read(src / f"{h}-{s}.gz")
                for p, t in zip(g["picks"], g["kg"], strict=True):
                    _, _, opts, a, _ = p
                    _, _, k, z = t
                    names = [
                        v[b][1].removesuffix("_CARD") if kind == 17 else None
                        for kind, b in opts
                    ]
                    for c in set(names) - {None}:
                        ids = [i for i, name in enumerate(names) if name == c]
                        ix = max(ids, key=lambda i: z[i])
                        if any(k[j] != k[ix] for j in ids):
                            raise ValueError("ambiguous repeated offer")
                        a0 = [ix] + [j for j in range(len(z)) if j not in ids]
                        stats[c].update(
                            rank_probe([z[j] for j in a0], [k[j] for j in a0], 0)
                        )
                        stats[c]["taken"] += int(names[a] == c)
            for c, (takes, seen) in report["cells"][label][h]["picks"].items():
                if (takes, seen) != (stats[c]["taken"], stats[c]["offers"]):
                    raise ValueError("different sample")
            table[label][h] = stats
    write(Path("results/graph-support.json"), table)


if __name__ == "__main__":
    run()
