"""Measure and redistribute ranking weight on the frozen policy's top comparisons."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from v9_collect import ROLES
from v9_data import decode
from v918_collect import ROLLS, spec
from v928_eight import prepare_eight
from v929_weight import weighted_pairs
from v931_chain import OUT as CONTROL

OUT = Path("runs/v932")


def leaders(logits):
    z = np.asarray(logits)
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError("expected finite legal logits")
    return set(np.flatnonzero(z == z.max()))


def reweight(pairs, logits):
    """Mix in the conditional distribution on pairs touching any tied leader."""
    top = leaders(logits)
    if any(
        not 0 <= i < len(logits)
        or not 0 <= j < len(logits)
        or i == j
        or not math.isfinite(w)
        or w <= 0
        for (i, j), w in pairs.items()
    ):
        raise ValueError("invalid pair or weight")
    total = math.fsum(pairs.values())
    touched = math.fsum(w for p, w in pairs.items() if not top.isdisjoint(p))
    if not touched or touched == total:
        return dict(pairs)
    return {
        p: w / 2 + (0 if top.isdisjoint(p) else (w / touched) * (total / 2))
        for p, w in pairs.items()
    }


def profile(pairs, logits):
    """Absolute slopes vs the scaled pair gap, before backprop through scaling."""
    top = leaders(logits)
    stats = Counter()
    for (i, j), w in pairs.items():
        gap = float(logits[i]) - float(logits[j])
        slope = float(np.exp(-np.logaddexp(0, gap)))
        stats.update(pairs=1, mass=w, slope=w * slope)
        if not top.isdisjoint((i, j)):
            stats.update(leader_pairs=1, leader_mass=w, leader_slope=w * slope)
        if j in top and i not in top:
            stats.update(challenges=1, challenge_mass=w)
    return stats


def reference_rows(key):
    _, schedule = spec(key)
    for (role, seed), indices in schedule.items():
        rows = {
            r["index"]: r["logits"].copy()
            for r in decode(ROLLS / key / "train" / f"{role}-{seed}.bin")
            if r["index"] in indices and r["dtype"] == 10
        }
        for ix in indices:
            yield role, ix, rows[ix]


def save_once(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"changed archive {path.name}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def preflight(menus, fingerprint, *, output=OUT, target=CONTROL):
    weights = json.loads((target / "weights.json").read_text())
    if fingerprint != weights["rank_grid_sha256"] or (
        json.loads((target / "repeats.json").read_text())
        != json.loads((output / "repeats.json").read_text())
    ):
        raise ValueError("ranking targets differ from control")
    report = {"rank_grid_sha256": fingerprint, "batches": {}}
    for key in ("A", "B"):
        stats = report["batches"][key] = {
            r: {"control": Counter(), "trial": Counter()} for r in ROLES
        }
        for (who, row, grid), (role, ix, z) in zip(
            menus[key], reference_rows(key), strict=True
        ):
            if (
                role != who
                or len(z) != grid.shape[1]
                or (
                    row is not None
                    and (row["index"] != ix or not np.array_equal(row["logits"], z))
                )
            ):
                raise ValueError("changed frozen menu")
            old = weighted_pairs(grid, 0.8)
            new = reweight(old, z)
            if old.keys() != new.keys() or not math.isclose(
                math.fsum(old.values()), math.fsum(new.values()), rel_tol=1e-12
            ):
                raise ValueError("changed pair set or menu mass")
            for label, pairs in (("control", old), ("trial", new)):
                c = stats[role][label]
                c.update(profile(pairs, z))
                c.update(menus=1, legal=len(z))
        for role in ROLES:
            w = weights["batches"][key][role]
            for c in stats[role].values():
                if c["pairs"] != w["weighted_pairs"] or not math.isclose(
                    c["mass"], w["mass"], rel_tol=1e-12
                ):
                    raise ValueError("different total training weight")
    if (
        output != OUT
        and target == CONTROL
        and report != json.loads((OUT / "focus.json").read_text())
    ):
        raise ValueError("different reference weights")
    save_once(output / "focus.json", report)
    return report


if __name__ == "__main__":
    preflight(*prepare_eight(output=OUT, boss_pool="mean_chain"))
