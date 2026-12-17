"""Evaluate saturation and repeated realization with both boss scores visible."""

import json
from collections import Counter

import numpy as np

from v9_collect import PARENT, ROLES, ROOT, read
from v9_eval import paired
from v9_score import fights, score
from v91_run import local_panel
from v92_rank import stable_pairs
from v95_repeat import DEST
from v96_repeat import existing
from v98_run import REFERENCE
from v910_collect import FIRST, OUT
from v910_run import CONTROL, MODEL


def two_scores(result, won):
    if not won:
        return 0.0, 0.0
    if len(result["per"]) != 2:
        raise ValueError("both boss scores required")
    a, b = (max(row.values()) for row in result["per"])
    if not 0 <= min(a, b) <= max(a, b) <= 1 or max(a, b) != result["S"]:
        raise ValueError("invalid encounter score")
    return max(a, b), (a + b) / 2


def count(summary, values):
    peak, mean = values
    summary["wins"] += 1
    summary["zero"] += int(peak == 0)
    summary["peak_full"] += int(peak == 1)
    summary["both_full"] += int(mean == 1)
    summary["peak_sum"] += peak
    summary["mean_sum"] += mean


def training(table):
    report = {}
    for role in ROLES:
        stats = Counter()
        spread = {}
        for label, folder in [("A", FIRST), ("B", OUT)]:
            identities = []
            for path in sorted((folder / "train").glob(f"{role}-*.gz")):
                roots = {}
                offered = set()
                for g in read(path)[1:]:
                    i, _, rep, choice, n = g["fork"]
                    for _, _, opts, _, _ in g["picks"]:
                        offered.update(idx for kind, idx in opts if kind == 17)
                    values = two_scores(score(fights(g), table, role), g["won"])
                    grid = roots.setdefault(i, np.full((2, 4, n, 2), np.nan))
                    if np.isfinite(grid[:, rep, choice]).any():
                        raise ValueError("duplicate continuation")
                    grid[:, rep, choice, 0] = int(g["won"])
                    grid[:, rep, choice, 1] = values
                    if g["won"]:
                        count(stats, values)
                identities.append(len(offered))
                for group in roots.values():
                    if not np.isfinite(group).all():
                        raise ValueError("incomplete grid")
                    stats["branches"] += group.shape[1] * group.shape[2]
                    pairs = []
                    for name, grid in zip(("peak", "mean"), group, strict=True):
                        labels = set(stable_pairs(grid, 0.8))
                        pairs.append(labels)
                        stats[name + "_pairs"] += len(labels)
                        stats[name + "_all_win"] += sum(
                            bool(grid[:, [i, j], 0].all()) for i, j in labels
                        )
                    stats["retained"] += len(pairs[0] & pairs[1])
                    stats["reversed"] += sum((j, i) in pairs[1] for i, j in pairs[0])
            if len(identities) != 8:
                raise ValueError("missing parents")
            spread[label] = sorted(identities)
        report[role] = {"stats": stats, "identities_per_parent": spread}
    if sum(r["stats"]["branches"] for r in report.values()) != 1480:
        raise ValueError("incomplete collection")
    return report


def evaluate(table, out, model, control, name, anchor):
    specs = {
        "V8-B": (PARENT, REFERENCE / "reference/V8-B", DEST / "V8-B"),
        anchor: (control, control.parent / "eval", control.parent / "repeat" / anchor),
        name: (model, out / "eval", out / "repeat" / name),
    }
    summary = json.loads((out / "pooled.json").read_text())
    result = {}
    for role in ROLES:
        vectors = {}
        counts = {}
        starts = None
        for label, (net, panel, repeat) in specs.items():
            tasks = local_panel(net, panel) + existing(repeat, net)
            ids = [s for r, s, _ in tasks if r == role]
            if (starts is not None and starts != ids) or len(set(ids)) != 96:
                raise ValueError("unpaired panels")
            starts = ids
            samples = []
            c = Counter()
            for r, _, path in tasks:
                if r != role:
                    continue
                (g,) = read(path)
                z = two_scores(score(fights(g), table, role), g["won"])
                if g["won"]:
                    count(c, z)
                samples.append([int(g["won"]), z[1], len(g["deck"]), g["removals"]])
            old = summary[role]["policies"][label]
            if (
                c["wins"] != old["wins"]
                or c["peak_full"] != old["saturated_wins"]
                or not np.isclose(c["peak_sum"] / len(samples), old["J"])
            ):
                raise ValueError("frozen proxy mismatch")
            counts[label] = {
                **c,
                "mean_win": c["mean_sum"] / max(1, c["wins"]),
                "mean_per_start": c["mean_sum"] / len(samples),
            }
            vectors[label] = np.asarray(samples)
        common = (vectors[anchor][:, 0] == 1) & (vectors[name][:, 0] == 1)
        diff = vectors[name][common, 1] - vectors[anchor][common, 1]
        intervals = paired(vectors[name], vectors[anchor])
        result[role] = {
            "policies": counts,
            "common_wins": int(common.sum()),
            "common_delta_mean": float(diff.mean()) if len(diff) else None,
            "delta_mean_win_95": intervals["S_win"],
            "delta_mean_per_start_95": intervals["J"],
        }
    return result


def run(out=OUT, model=MODEL, control=CONTROL, name="V9.10", anchor="V9.9"):
    table = json.loads((ROOT / "calibration.json").read_text())
    result = {
        "training": training(table),
        "evaluation": evaluate(table, out, model, control, name, anchor),
    }
    (out / "boss.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


if __name__ == "__main__":
    run()
