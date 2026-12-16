"""Evaluation-only join. Frozen policy reports and community counts enter here."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from community_eval import SOURCE

ROOT = Path("runs/v5")


def merge(pairs):
    taken = Counter()
    offered = Counter()
    for k, (a, b) in pairs.items():
        if k.startswith("other_"):
            continue
        name = k.removesuffix("_CARD")
        taken[name] += a
        offered[name] += b
    return {k: (taken[k], offered[k]) for k in offered}


def compare(panel, community, writer):
    agents = [
        m
        for m in ("instinct", "v4", "v5", "v6", "v6r", "v7i", "v7", "v7base", "v7raw")
        if m in panel["Silent"]
    ]
    writer.writerow(
        ["role", "card"]
        + [
            f"{m}_{k}"
            for m in ["community", *agents]
            for k in ["taken", "offered", "pick_rate"]
        ]
    )
    out = {
        "source": SOURCE,
        "community_records": community["total"],
        "per_role": panel["per_role"],
    }
    for c in ("Ironclad", "Silent"):
        human = community["out"][c.upper()]
        counts = {
            "community": human["cards"],
            **{m: merge(panel[c][m]["picks"]) for m in agents},
        }
        for name in sorted(set.union(*(set(v) for v in counts.values()))):
            row = [c, name]
            for rates in counts.values():
                a, b = rates.get(name, (0, 0))
                if not 0 <= a <= b:
                    raise ValueError("Impossible pick rate")
                row.extend([a, b, f"{a / b:.6f}" if b else ""])
            writer.writerow(row)
        keys = [
            k
            for k in counts["community"]
            if counts["community"][k][1] >= 100
            and all(counts[m].get(k, (0, 0))[1] >= 20 for m in agents)
        ]
        out[c] = {k: v for k, v in human.items() if k != "cards"}
        out[c]["common_cards"] = len(keys)

        def rate(m, k, counts=counts):
            a, b = counts[m][k]
            return a / b

        for ref in ["community", "instinct"]:
            out[c][f"mean_absolute_gap_to_{ref}"] = {
                m: sum(abs(rate(m, k) - rate(ref, k)) for k in keys) / len(keys)
                if keys
                else None
                for m in agents
            }
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    args = cli.parse_args()
    panel = json.loads(args.panel.read_text())
    community = json.loads((ROOT / "community.json").read_text())
    with args.panel.with_suffix(".csv").open("w", newline="") as f:
        out = compare(panel, community, csv.writer(f, lineterminator="\n"))
    args.panel.with_suffix(".gaps.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)
