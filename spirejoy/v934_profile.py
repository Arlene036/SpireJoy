"""Check repeated-use labels against the frozen control before joint training."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from v9_collect import ROLES
from v928_eight import prepare_eight
from v929_weight import describe, weighted_pairs
from v931_chain import diagnostic
from v932_focus import preflight as focus
from v932_focus import save_once
from v934_reuse import OUT, measure

CONTROL = Path("runs/v933")


def contrast(old, new):
    if old.shape != new.shape or not np.array_equal(old[:, :, 0], new[:, :, 0]):
        raise ValueError("changed matched wins or coverage")
    before, after = [weighted_pairs(g, 0.8) for g in (old, new)]
    delta = new[:, :, 1] - old[:, :, 1]
    if np.any(delta < -1e-12) or np.any(delta > 0.125 + 1e-12):
        raise ValueError("invalid repeat credit")
    return Counter(
        continuations=int(delta.size),
        wins=int(old[:, :, 0].sum()),
        score_chain_sum=float(old[:, :, 1].sum()),
        score_reuse_sum=float(new[:, :, 1].sum()),
        original_pairs=len(before),
        reversed=sum((j, i) in after for i, j in before),
        changed_scores=int((delta > 1e-12).sum()),
    )


def preflight(menus, fingerprint, *, output=OUT):
    if output != OUT:
        raise ValueError("invalid target folder")
    original, signature = prepare_eight(output=CONTROL, boss_pool="mean_chain")
    if (
        signature
        != json.loads((CONTROL / "V9/summary.json").read_text())["rank_grid_sha256"]
    ):
        raise ValueError("changed control fingerprint")
    report = {
        "rank_grid_sha256": fingerprint,
        "control_sha256": signature,
        "batches": {},
    }
    for key in ("A", "B"):
        batch = report["batches"][key] = {}
        for role in ROLES:
            stats = Counter()
            grids = []
            for (a, _, old), (b, _, new) in zip(original[key], menus[key], strict=True):
                if a != b:
                    raise ValueError("unmatched role")
                if a == role:
                    stats.update(contrast(old, new))
                    grids.append(new)
            batch[role] = dict(describe(grids), **stats)
    profile = json.loads((OUT / "profile.json").read_text())
    for role in ROLES:
        observed = Counter(profile[role]["first"]) + Counter(profile[role]["second"])
        totals = Counter()
        for batch in report["batches"].values():
            totals.update(batch[role])
        if (
            observed["runs"] != totals["continuations"]
            or observed["wins"] != totals["wins"]
            or any(
                not math.isclose(observed[k], totals[k], abs_tol=1e-9)
                for k in ("score_chain_sum", "score_reuse_sum")
            )
        ):
            raise ValueError("training profile differs from ranking labels")
    save_once(OUT / "weights.json", report)
    focus(menus, fingerprint, output=OUT, target=OUT)
    return report


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    save_once(OUT / "profile.json", diagnostic(measure))
    preflight(*prepare_eight(output=OUT, boss_pool="mean_reuse"))
    print("matched all natural parents, paired legal outcomes and ranking labels")
