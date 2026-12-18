"""Continuous weights for same-menu paired simulated returns."""

import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

from v9_collect import ROLES
from v928_eight import OUT as CONTROL
from v928_eight import paired_returns, prepare_eight, stable_eight

OUT = Path("runs/v929")


def weighted_pairs(grid, alpha, *, joint_wins=False):
    """Return oriented pairs and weights, divided by possible pairs per menu."""
    r = paired_returns(grid, alpha)
    if not (0 <= alpha <= 1) or r.shape[1] < 2:
        raise ValueError("expected competing actions and bounded reward")
    size = math.comb(r.shape[1], 2)
    pairs = {}
    for i, j in combinations(range(r.shape[1]), 2):
        delta = r[:, i] - r[:, j]
        if joint_wins:
            # Keep the original eight-draw denominator, with zero evidence
            # on any draw where the two choices did not both win.
            delta = delta * grid[:, i, 0] * grid[:, j, 0]
        gap = float(delta.mean())
        if abs(gap) <= 1e-12:
            continue
        se2 = float(delta.var(ddof=1) / len(delta))
        reliability = gap**2 / (gap**2 + se2)
        pair = (i, j) if gap > 0 else (j, i)
        pairs[pair] = abs(gap) * reliability / size
    return pairs


def describe(grids):
    """Report mass concentration within one update and one character."""
    counts = Counter()
    menus = []
    pairs = []
    for grid in grids:
        hard = set(stable_eight(grid, 0.8))
        soft = weighted_pairs(grid, 0.8)
        mass = math.fsum(soft.values())
        menus.append(mass)
        pairs.extend(soft.values())
        counts.update(
            menus=1,
            legal=grid.shape[1],
            possible=math.comb(grid.shape[1], 2),
            hard_pairs=len(hard),
            hard_menus=int(bool(hard)),
            hard_options=len({v for p in hard for v in p}),
            weighted_pairs=len(soft),
            weighted_menus=int(bool(soft)),
            weighted_options=len({v for p in soft for v in p}),
            shared=len(hard.intersection(soft)),
            mass_on_hard=math.fsum(soft[p] for p in hard),
            mass_on_new_menus=0 if hard else mass,
        )
    total = math.fsum(menus)
    if total <= 0 or counts["shared"] != counts["hard_pairs"]:
        raise ValueError("no evidence or lost a robust pair")
    counts.update(
        mass=total,
        max_menu_share=max(menus) / total,
        effective_menus=total**2 / math.fsum(x * x for x in menus),
        effective_pairs=total**2 / math.fsum(x * x for x in pairs),
    )
    return dict(counts)


def preflight(menus, fingerprint):
    if json.loads((CONTROL / "repeats.json").read_text()) != json.loads(
        (OUT / "repeats.json").read_text()
    ):
        raise ValueError("different paired returns")
    report = {"rank_grid_sha256": fingerprint, "batches": {}}
    for key in ("A", "B"):
        report["batches"][key] = {
            r: describe(g for who, _, g in menus[key] if r == who) for r in ROLES
        }
    path = OUT / "weights.json"
    if path.exists():
        if json.loads(path.read_text()) != report:
            raise ValueError("weight profile changed on resume")
    else:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(path)
    return report


if __name__ == "__main__":
    print(preflight(*prepare_eight(output=OUT)))
