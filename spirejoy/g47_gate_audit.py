"""Measure take/skip errors at fixed conditional ranks, with independent confirmation."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g46_diagnose import preference
from g46_train import paired
from g47_fixed import policies


def compare(row, ref, gate):
    take = row["cls_kind"] == 17
    skip = row["cls_kind"] == 18
    if skip.sum() != 1 or not take.any():
        return None
    conditional = prob(ref[take])
    if not np.allclose(conditional, prob(gate[take]), atol=1e-8, rtol=0):
        raise ValueError("card ranking changed")
    old, new = (prob(z)[take].sum() for z in (ref, gate))
    first, confirm = (preference(row, "new", b).mean(0) for b in (False, True))
    a, b = (q[take] - q[skip][0] for q in (first, confirm))

    def status(x):
        if x.mean() <= 0 and x.max() > 0:
            return "mixed"
        if x.min() > 0:
            return "all_positive"
        if x.max() <= 0:
            return "no_positive"
        return "positive_mean"

    gap = conditional @ b
    direct = (prob(gate) - prob(ref)) @ confirm
    if abs(direct - (new - old) * gap) > 1e-8:
        raise ValueError("gate decomposition failed")
    return status(a), {
        "old_take": old,
        "new_take": new,
        "uniform_advantage": b.mean(),
        "rank_advantage": gap,
        "benefit": direct,
        "active_mass": prob(ref)[take | skip].sum(),
        "first_rank": a @ conditional,
        "confirmed_mixed": float(status(b) == "mixed"),
        "both_rank_positive": float(a @ conditional > 0 and gap > 0),
    }


def matched(entries, scale):
    """Match uptake on the same menus without using rewards for calibration."""
    old, new, mass, adv = np.array(
        [
            [e[k] for e in entries]
            for k in ("old_take", "new_take", "active_mass", "rank_advantage")
        ]
    )
    if np.any(mass <= 0) or np.any(new >= mass) or np.any(new <= 0):
        raise ValueError("degenerate gate")
    z = scale * (np.log(new) - np.log(mass - new))
    low, high = -128.0, 128.0
    for _ in range(70):
        middle = (low + high) / 2
        if (mass / (1 + np.exp(-z - middle))).sum() < old.sum():
            low = middle
        else:
            high = middle
    proposed = mass / (1 + np.exp(-z - middle))
    if abs(proposed.mean() - old.mean()) > 1e-10:
        raise ValueError("failed to align uptake")
    shift = (proposed - old) * adv
    return {
        "offset": float(middle),
        "take": float(proposed.mean()),
        "gain": float(shift.mean()),
        "redistributed": float(np.abs(proposed - old).mean() / 2),
    }


def audit(rows):
    z = policies(rows, ["rank47", "draft47"])
    groups = defaultdict(list)
    for r, x, y in zip(rows, z["rank47"], z["draft47"], strict=True):
        result = compare(r, x, y)
        if result is not None:
            name, entry = result
            groups["all"].append(entry)
            groups[name].append(entry)
            if name == "mixed" and entry["first_rank"] > 0:
                groups["mixed_rank_positive"].append(entry)
    # A constant take probability at the same mean isolates state discrimination.
    for name in ("old_take", "new_take"):
        center = np.mean([e[name] for e in groups["all"]])
        for e in groups["all"]:
            e[name + "_vs_flat"] = (e[name] - center) * e["rank_advantage"]
    return {
        "matched": {str(k): matched(groups["all"], k) for k in (0, 1, 4, 8)},
        **{
            name: {
                "n": len(records),
                **{k: interval([e[k] for e in records]) for k in records[0]},
            }
            for name, records in groups.items()
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, info = paired("panel")
    report = {h: audit([r for r in rows if r["hero"] == h]) for h in HEROES}
    Path("results/graph47-gate.json").write_text(encode(report) + "\n")
