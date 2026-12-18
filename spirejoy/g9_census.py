"""Coverage is calculated before scoring, independent of terminal results."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from g9_collect import BASE, OUT, ROLES, TRAIN, buckets, read, write
from kg_report import load_vocab

PUBLIC = Path("results/graph9-coverage.json")


def census():
    names = load_vocab()
    jobs = json.loads((OUT / "lock.json").read_text())["roots"]
    report = {}
    for h in ROLES:
        seen = {k: [set() for _ in range(3)] for k in ["all", "sparse", "wide"]}
        by_card = defaultdict(Counter)
        counts = {k: Counter() for k in seen}
        for s in TRAIN:
            run = f"{h}-{s}"
            g, b, *_ = read(BASE / (run + ".gz"))
            old = b["fork"][0]
            indices = jobs[run]
            if old in indices or len(indices) != len(set(indices)):
                raise ValueError("overlapping roots")
            for p, q in zip(g["picks"], g["kg"], strict=True):
                act, _, opts, _, i = p
                if len(opts) < 2:
                    continue
                columns = ["all"]
                if i == old:
                    columns.append("sparse")
                if i == old or i in indices:
                    columns.append("wide")
                for c in columns:
                    counts[c].update({"menus": 1, "options": len(opts), f"act{act}": 1})
                for key in buckets(p, q):
                    for c in columns:
                        seen[c][key[0]].add(key)
                        if key[0] == 0:
                            by_card[names[key[1]][1].removesuffix("_CARD")][c] += 1
        for c, sets in seen.items():
            counts[c].update(
                dict(
                    zip(
                        ["identities", "supply_bins", "contexts"],
                        map(len, sets),
                        strict=True,
                    )
                )
            )
        report[h] = {"coverage": counts, "cards": by_card}
    return report


if __name__ == "__main__":
    result = census()
    write(PUBLIC, result)
    for k, v in result.items():
        print(k, v["coverage"])
