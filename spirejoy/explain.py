"""Export every joint override, including exact signed terms in the adapter."""

import csv
import json
from collections import Counter
from pathlib import Path

from arena import CHARS, TEST
from policy import concepts, features, options, preference, top_two


def explain(p, w):
    pair = top_two(p)
    if len(pair) < 2:
        return {}
    first, second = pair
    fs = list(features(p, 8))
    counts = Counter(fs[second])
    counts.subtract(fs[first])
    terms = {k: v * w.get(k, 0) for k, v in counts.items() if v and w.get(k, 0)}
    terms["原版首选优势"] = -1.5
    assert abs(sum(terms.values()) - preference(w, p)) < 1e-8
    return dict(sorted(terms.items(), key=lambda x: -abs(x[1])))


def export():
    weights = json.loads(Path("models/rl1.json").read_text())
    rows = []
    for c in CHARS:
        for seed in TEST:
            d = json.loads(Path(f"runs/joint/{c}-{seed}.json").read_text())
            for i, p in enumerate(d["picks"]):
                t = p["teacher"]
                choice = p["selected"]
                if choice == t:
                    continue
                values = explain(p, weights[c])
                assert sum(values.values()) > 0
                rows.append(
                    {
                        "character": c,
                        "seed": seed,
                        "pick": i + 1,
                        "floor": p["floor"],
                        "original": options(p)[t],
                        "joint": options(p)[choice],
                        "state": " / ".join(concepts(p)),
                        "margin": round(sum(values.values()), 5),
                        "signed_terms": json.dumps(values, ensure_ascii=False),
                    }
                )
    with open("overrides.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "character",
                "seed",
                "pick",
                "floor",
                "original",
                "joint",
                "state",
                "margin",
                "signed_terms",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    export()
