"""Post-hoc decomposition of the highlight gap for paired openings.

Conditioning on both actors winning is descriptive. The predeclared evaluation
uses every opening, including both-loss and one-sided-win pairs.
"""

import json
from pathlib import Path

import numpy as np

from g19_run import read
from g21_collect import write
from g21_eval import DEST, check
from g21_run import FOLDER, ROLES, TEST
from kg_report import Pulse, mesh_observe, strip, thin


def category(pulse, key, role, seed):
    (game,) = read(FOLDER / key / f"{role}-{seed}.gz")
    if not game["won"]:
        return 0
    game.pop("kg")
    value = pulse.target(thin(mesh_observe.strip(strip(game))))
    return 1 + int(value >= pulse.reference["cut"])


def compare(pairs):
    a = np.asarray(pairs, dtype=int)
    if a.ndim != 2 or a.shape[1] != 2 or np.any((a < 0) | (a > 2)):
        raise ValueError("expected pairs of loss, win or highlight")
    grid = np.bincount(3 * a[:, 0] + a[:, 1], minlength=9).reshape(3, 3)
    common = grid[1:, 1:].sum()
    within = grid[1, 2] - grid[2, 1]
    unilateral = grid[0, 2] - grid[2, 0]
    total = grid[:, 2].sum() - grid[2, :].sum()
    if within + unilateral != total:
        raise ValueError("inconsistent margin")
    return {
        "table": grid.tolist(),
        "common_wins": int(common),
        "within": int(within),
        "one_sided": int(unilateral),
        "total": int(total),
    }


def audit(result, reference):
    if result["locks"] != reference["locks"] or reference["subset_only"]:
        raise ValueError("wrong policy")
    for h in ROLES:
        table = np.asarray(result[h]["table"])
        for k, m in [("win", table.sum(1)), ("guide", table.sum(0))]:
            c = reference["cells"][k][h]
            if [m.sum(), sum(m[1:]), m[2]] != [c["runs"], c["wins"], c["high"]]:
                raise ValueError((k, h, "inconsistent totals"))


def main():
    dest = Path("results/graph21-paired-wins.json")
    data = {
        "locks": check(),
        "rows": "win",
        "columns": "guide",
        "categories": ["loss", "ordinary_win", "highlight"],
    }
    all_pairs = []
    for h in ROLES:
        pulse = Pulse(h)
        pairs = [[category(pulse, k, h, s) for k in ("win", "guide")] for s in TEST]
        all_pairs.extend(pairs)
        data[h] = compare(pairs)
        print(h, data[h], flush=True)
    data["all"] = compare(all_pairs)
    print(data["all"], flush=True)
    if DEST.is_file():
        audit(data, json.loads(DEST.read_text()))
    write(dest, data)


if __name__ == "__main__":
    main()
