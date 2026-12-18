"""Measure direct label changes on the actual PPO samples before normalization."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from v9_collect import ROLES, ROOT


def compare(before, after):
    """Held values cancel. No inference about realized gradients or policy changes."""
    weights = []
    delta = []
    for x, y in zip(before, after, strict=True):
        if any(
            x.get(k) != y.get(k)
            for k in ("index", "a", "dtype", "is_combat", "suffix", "weight")
        ) or not np.array_equal(x["h"], y["h"]):
            raise ValueError("different sample")
        if x["adv"][0] != y["adv"][0] or x["target"][0] != y["target"][0]:
            raise ValueError("changed win signal")
        weights.append(x.get("weight", 1.0))
        delta.append(abs(y["adv"][1] - x["adv"][1]))
    w = np.asarray(weights)
    d = np.asarray(delta)
    if not len(w) or not np.isfinite(d).all() or not (w > 0).all():
        raise ValueError("invalid panel")
    return {
        "rows": len(w),
        "weight": float(w.sum()),
        "changed_weight": float(w[d > 1e-9].sum()),
        "above_0.001_weight": float(w[d > 0.001].sum()),
        "mean_abs_delta_J_adv": float(np.average(d, weights=w)),
    }


def panel(model, table, folder, block, pool, *, combat_lam=0.95):
    from v9_train import prepare
    from v97_sampling import expand

    dense = defaultdict(list)
    tasks = [(r, s, folder / "train" / f"{r}-{s}.gz") for s in block for r in ROLES]
    groups, _, _ = prepare(
        tasks,
        model,
        table,
        block.start,
        build_lam=1.0,
        combat_lam=combat_lam,
        all_rewards=dense,
        boss_pool=pool,
    )
    result = {}
    for role in ROLES:
        for combat in (False, True):
            rows = groups[role, combat, False] + groups[role, combat, True]
            if not combat:
                rows = expand(rows, dense[role])
            result[role, "combat" if combat else "build"] = rows
    return result


def run(*, combat_lam=0.95):
    import torch

    from v9_train import restore
    from v98_run import SOURCE
    from v910_collect import BLOCK, SECOND
    from v913_run import OUT

    torch.set_num_threads(1)
    model, _ = restore(SOURCE)
    table = json.loads((ROOT / "calibration.json").read_text())
    result = {}
    for label, block in (("A", BLOCK), ("B", SECOND)):
        a = panel(model, table, OUT / label, block, "mean_full", combat_lam=combat_lam)
        result[label] = {}
        for pool in ("mean_effect", "mean_curve"):
            b = panel(model, table, OUT / label, block, pool, combat_lam=combat_lam)
            audit = {
                r: {t: compare(a[r, t], b[r, t]) for t in ("combat", "build")}
                for r in ROLES
            }
            if not all(
                np.isclose(x["weight"], 1024)
                for d in audit.values()
                for x in d.values()
            ):
                raise ValueError("changed budget")
            result[label][pool] = audit
            a = b
    return result


if __name__ == "__main__":
    from v921_run import write

    write(Path("runs/v923/credit.json"), run())
