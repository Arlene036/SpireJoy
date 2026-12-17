"""Explore within-menu tradeoffs on existing four-repeat V9 simulator logs."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import mean

from experience_vector import DIMENSIONS, Taste, evidence
from v9_collect import ROLES, read, train_starts
from video_rules_audit import check_manifest

PREFERENCES = {
    "general": Taste(),
    "burst": Taste(burst=1),
    "chain": Taste(chain=1),
    "reuse": Taste(reuse=1),
    "opening": Taste(opening=1),
    "sustain": Taste(sustain=1),
}


def option(rows):
    if len(rows) != 4 or not all(rows):
        raise ValueError("expected four wins")
    out = {k: mean(row["vector"][k] for row in rows) for k in DIMENSIONS}
    for k in ("base", "traced_fraction", "unknown_fraction"):
        out[k] = mean(r[k] for r in rows)
    return out


def preferences(rows):
    return {k: mean(p.score(r["vector"]) for r in rows) for k, p in PREFERENCES.items()}


def menus(games):
    natural, *branches = games
    offers = {i: (a, len(opts)) for a, _, opts, _, i in natural["picks"]}
    roots = {}
    for b in branches:
        i, a, r, j, n = b["fork"]
        if offers.get(i) != (a, n) or r not in range(4) or j not in range(n):
            raise ValueError("invalid menu")
        old, grid = roots.setdefault(a, (i, {}))
        if old != i or (r, j) in grid:
            raise ValueError("invalid repeat")
        grid[r, j] = evidence(b)
    if set(roots) != {a for a, _ in offers.values()}:
        raise ValueError("missing act")
    for act, (i, grid) in roots.items():
        n = offers[i][1]
        if len(grid) != 4 * n:
            raise ValueError("incomplete grid")
        yield act, [[grid[r, j] for r in range(4)] for j in range(n)]


def audit(root, role):
    candidates = []
    pairs = 0
    screens = 0
    for step in range(4):
        path = root / "r0" / f"{step:02d}" / ("V9-data" if step else "initial")
        starts = train_starts(0, step)
        check_manifest(path, "train", starts)
        for start in starts:
            for act, choices in menus(read(path / f"{role}-{start}.gz")):
                screens += 1
                for a, b in combinations([row for row in choices if all(row)], 2):
                    pairs += 1
                    va, vb = preferences(a), preferences(b)
                    if va["burst"] < vb["burst"]:
                        va, vb, a, b = vb, va, b, a
                    gap = min(va["burst"] - vb["burst"], vb["reuse"] - va["reuse"])
                    if gap > 0:
                        candidates.append((gap, act, a, b))
    result = {
        "menus": screens,
        "pairs": pairs,
        "reversals": len(candidates),
        "both_margins_above_005": sum(c[0] > 0.05 for c in candidates),
    }
    if candidates:
        gap, act, a, b = max(candidates, key=lambda c: c[0])
        result["illustration"] = {
            "act": act,
            "smaller_margin": gap,
            "A": option(a),
            "B": option(b),
            "means_A": preferences(a),
            "means_B": preferences(b),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/v9"))
    args = parser.parse_args()
    print(
        json.dumps(
            {role: audit(args.root, role) for role in ROLES}, indent=2, allow_nan=False
        )
    )
