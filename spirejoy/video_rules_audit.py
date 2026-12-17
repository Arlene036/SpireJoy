"""Rescore fixed V9 event logs. The calibration set is exploratory, never human evidence."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from v9_collect import CAL, PANEL, ROLES, read, train_starts
from v9_score import fights, score
from video_rules import AXES, blend, combine, profile, terminal, utility

VARIANTS = ("v9", "hard", "blend", "inclusive_burst", "cycle_focus")
TABLE = json.loads((Path(__file__).parent / "results/v9-calibration.json").read_text())


def measure(game, role):
    result = terminal(game)
    if not result["W"]:
        return None
    rows = result["profiles"]
    axes = profile(rows)
    return {
        **axes,
        "v9": score(fights(game), TABLE, role)["S"],
        "hard": max(axes.values()),
        "blend": result["J"],
        "cycle_focus": utility(axes, focus="return"),
        "inclusive_burst": combine(rows, inclusive=True),
        "return_lift": result["J"] - blend(dict(axes, **{"return": 0})),
        "unattributed": sum(r["unattributed"] for r in rows),
        "traced": sum(r["traced"] for r in rows),
        "total": sum(r["total"] for r in rows),
        "turns": sum(r["turns"] for r in rows),
        "deck_size": len(game["deck"]),
    }


def summarize(records):
    won = {i: r for i, r in records.items() if r is not None}
    if not won:
        return {"starts": len(records), "wins": 0}
    x = {k: np.array([r[k] for r in won.values()]) for k in next(iter(won.values()))}
    return {
        "starts": len(records),
        "wins": len(won),
        "means": {
            k: float(x[k].mean())
            for k in (*AXES, *VARIANTS, "return_lift", "deck_size", "turns")
        },
        "mean_J_per_start": float(x["blend"].sum() / len(records)),
        "full": {k: int((x[k] == 1).sum()) for k in VARIANTS},
        "std": {k: float(x[k].std()) for k in VARIANTS},
        "unknown_fraction": float(x["unattributed"].sum() / x["total"].sum()),
        "play_traced_fraction": float(x["traced"].sum() / x["total"].sum()),
        "return_observed": int((x["return"] > 0).sum()),
        "unique_peak": {
            k: sum(r[k] > max(r[j] for j in AXES if k != j) for r in won.values())
            for k in AXES
        },
        "return_contributes": int((x["return_lift"] > 1e-12).sum()),
        "inclusive_changes_over_005": int(
            (x["inclusive_burst"] - x["blend"] > 0.05).sum()
        ),
    }


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("unpaired starts")
    same = [(left[i], right[i]) for i in left if left[i] and right[i]]
    return {
        "both_won": len(same),
        "difference_on_common_wins": {
            k: float(np.mean([r[k] - l[k] for l, r in same]))
            for k in (*VARIANTS, *AXES)
        }
        if same
        else {},
    }


def check_manifest(path, mode, starts):
    meta = json.loads((path / "config.json").read_text())
    if len(meta) != 5 or meta[0] != mode or meta[4] != list(starts):
        raise ValueError(f"wrong split {path.name}")
    return meta[1:4]


def grids(main, branches, role):
    """Rebuild paired four-repeat grids, checking roles of natural and forced steps."""
    menus = {idx: (act, len(options)) for act, _, options, _, idx in main["picks"]}
    roots = {}
    acts = {}
    for g in branches:
        idx, act, rep, action, n = g["fork"]
        if (
            menus.get(idx) != (act, n)
            or acts.setdefault(act, idx) != idx
            or not 0 <= rep < 4
            or not 0 <= action < n
        ):
            raise ValueError("fork menu mismatch")
        grid = roots.setdefault(idx, np.full((4, n, 1 + len(VARIANTS)), np.nan))
        if not np.isnan(grid[rep, action, 0]):
            raise ValueError("duplicate suffix")
        row = measure(g, role)
        grid[rep, action] = (
            [0] * (1 + len(VARIANTS))
            if row is None
            else [1, *(row[k] for k in VARIANTS)]
        )
    if set(acts) != {v[0] for v in menus.values()} or any(
        not np.isfinite(g).all() for g in roots.values()
    ):
        raise ValueError("missing suffix or menu")
    return roots


def stability(blocks):
    """Predict the direction on one repeat from three others, even if weak.

    Evaluate all variants on exactly the same pairs with both options always
    winning. Half credit for an undetermined sign or a tie. Bootstrap parents.
    """
    count = sum(map(len, blocks.values()))
    if not count:
        return {"pairs": 0}
    mat = np.zeros((len(blocks), len(VARIANTS), 5))
    for b, rows in enumerate(blocks.values()):
        for diff in rows:
            if diff.shape != (4, len(VARIANTS)) or not np.isfinite(diff).all():
                raise ValueError("four complete repeats required")
            for idx, target in enumerate(diff):
                others = np.delete(diff, idx, axis=0)
                pred = others.mean(0)
                sign = np.sign(np.round(pred, 12)) * np.sign(np.round(target, 12))
                strict = (abs(pred) * 0.8 >= 0.10 - 1e-12) & np.all(
                    others * pred > 0, axis=0
                )
                mat[b, :, 0] += 1
                mat[b, :, 1] += (1 + sign) / 2
                mat[b, :, 2] += sign == 0
                mat[b, :, 3] += strict
                mat[b, :, 4] += strict * ((1 + sign) / 2)
    sums = mat.sum(0)
    rng = np.random.default_rng(391)
    boot = mat[rng.integers(0, len(mat), (3000, len(mat)))].sum(1)
    boot = boot[boot[:, 0, 0] > 0]
    rates = boot[:, :, 1] / boot[:, :, 0]

    def interval(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    return {
        "pairs": count,
        "parents": len(blocks),
        "active_parents": sum(bool(x) for x in blocks.values()),
        "folds": 4 * count,
        "by_rule": {
            k: {
                "agreement": w / n,
                "ties": int(t),
                "interval": interval(rates[:, j]),
                "delta_vs_v9_interval": interval(rates[:, j] - rates[:, 0]),
                "strict_folds": int(a),
                "strict_agreement": s / a if a else None,
            }
            for j, (k, (n, w, t, a, s)) in enumerate(zip(VARIANTS, sums, strict=True))
        },
    }


def audit(root):
    out = {"manifests": {}, "roles": {}}
    for role in ROLES:
        panels = {}
        for label, rel, mode, starts in [
            ("cal", "cal", "cal", CAL),
            ("parent", "pilot/V8-B", "eval", PANEL),
            ("step4", "quick-4/V9", "eval", PANEL),
        ]:
            path = root / rel
            out["manifests"][label] = check_manifest(path, mode, starts)
            panels[label] = {}
            for seed in starts:
                (game,) = read(path / f"{role}-{seed}.gz")
                if "fork" in game:
                    raise ValueError("unexpected intervention")
                panels[label][seed] = measure(game, role)
        if out["manifests"]["parent"][0] != out["manifests"]["step4"][0]:
            raise ValueError("different panel collectors")
        counts = Counter()
        blocks = defaultdict(list)
        for step in range(4):
            path = root / "r0" / f"{step:02d}" / ("V9-data" if step else "initial")
            starts = train_starts(0, step)
            out["manifests"][f"train_{step}"] = check_manifest(path, "train", starts)
            for seed in starts:
                main, *branches = read(path / f"{role}-{seed}.gz")
                counts["suffixes"] += len(branches)
                block = blocks[seed]
                for grid in grids(main, branches, role).values():
                    counts["menus"] += 1
                    for i, j in combinations(range(grid.shape[1]), 2):
                        counts["pairs"] += 1
                        if grid[:, [i, j], 0].all():
                            block.append(grid[:, i, 1:] - grid[:, j, 1:])
        out["roles"][role] = {
            **{k: summarize(rows) for k, rows in panels.items()},
            "step4_vs_parent": compare(panels["parent"], panels["step4"]),
            "forks": dict(counts),
            "all_won": stability(blocks),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/v9"))
    args = p.parse_args()
    print(json.dumps(audit(args.root), indent=2, allow_nan=False))
