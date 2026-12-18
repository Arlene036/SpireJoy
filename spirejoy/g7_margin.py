"""Post-evaluation audit over all offered cards. Never used by optimization."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g7_high import NAME
from g7_run import OUT, ROLES, STARTS, read, write
from kg_report import load_vocab

RESULT = Path("results/graph7-margins.json")


def difference(z, i):
    return z[i] - max(z[:i] + z[i + 1 :])


def tabulate(arms, folder, seeds):
    vocab = load_vocab()
    out = {}
    for arm in arms:
        out[arm] = {}
        for h in ROLES:
            rows = defaultdict(list)
            for s in seeds:
                (g,) = read(folder / arm / f"{h}-{s}.gz")
                for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
                    if len(z) < 2:
                        continue
                    for vid in {vid for kind, vid in p[2] if kind == 17}:
                        indices = [i for i, o in enumerate(p[2]) if o == [17, vid]]
                        key = vocab[vid][1].removesuffix("_CARD")
                        a = max(difference(raw, i) for i in indices)
                        b = max(difference(z, i) for i in indices)
                        rows[key].append(
                            [
                                any(x[indices[0]]),
                                x[indices[0]][4] > 0,
                                p[3] in indices,
                                b > a + 1e-5,
                                a,
                                b,
                            ]
                        )
            stats = out[arm][h] = {}
            for key, r in rows.items():
                x = np.array(r)
                stats[key] = {
                    "menus": len(x),
                    "connected": int(sum(x[:, 0])),
                    "supply": int(sum(x[:, 1])),
                    "took": int(sum(x[:, 2])),
                    "improved": int(sum(x[:, 3])),
                    "median_before": float(np.median(x[:, 4])),
                    "median_after": float(np.median(x[:, 5])),
                }
    return out


def main():
    out = tabulate(("active", "double", NAME), OUT, STARTS)
    write(RESULT, out)
    for key in ["MASTER_PLANNER", "CORROSIVE_WAVE", "GRAND_FINALE"]:
        print(key, json.dumps(out[NAME]["Silent"].get(key)))


if __name__ == "__main__":
    main()
