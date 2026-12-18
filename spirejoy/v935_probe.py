"""Source-only gradient check on complete frozen fork menus. No natural eval data."""

import json
import math
from collections import Counter
from pathlib import Path

import torch

from v9_collect import ROLES
from v9_data import decode
from v9_train import matched_scale, rank_penalty
from v918_collect import ROLLS, spec
from v928_eight import prepare_eight
from v929_weight import weighted_pairs
from v932_focus import preflight as focus
from v932_focus import reweight, save_once
from v933_context import contextual_rows
from v934_reuse import OUT as CONTROL

OUT = Path("runs/v935")


def probe(entries, *, detach):
    rows = [
        (
            r,
            torch.tensor(r["logits"], dtype=torch.float64, requires_grad=True),
            torch.tensor(r["logits"], dtype=torch.float64),
        )
        for r, _ in entries
    ]
    centered, _ = contextual_rows(rows)
    losses = []
    for (_, scores, ref), (_, weights) in zip(centered, entries, strict=True):
        z = matched_scale(scores, ref, detach_spread=detach)
        losses.extend(w * rank_penalty(z[i] - z[j]) for (i, j), w in weights.items())
    mass = math.fsum(w for _, weights in entries for w in weights.values())
    loss = torch.stack(losses).sum() / (2 * mass)
    grads = torch.autograd.grad(loss, [z for _, z, _ in rows])
    result = Counter(menus=len(entries), loss=float(loss.detach()))
    for (_, z, _), grad, (_, weights) in zip(rows, grads, entries, strict=True):
        result["grad_sq"] += float(grad.square().sum())
        # Decompose the adjustment along and perpendicular to the logits.
        centered_z = z.detach() - z.detach().mean()
        radial = float(grad @ centered_z)
        result["radial_sq"] += radial**2 / max(float(centered_z.square().sum()), 1e-24)
        result["shrinking"] += int(radial > 0)
        for (i, j), w in weights.items():
            if z[j] == z.max() and z[i] < z[j]:
                d = float(grad[j] - grad[i])
                result.update(
                    challenges=1,
                    toward=int(d > 0),
                    slope_sum=d,
                    mass=w,
                    toward_mass=w * int(d > 0),
                    weighted_slope_sum=w * d,
                )
    return result


def measure(menus):
    report = {}
    for key in ("A", "B"):
        _, schedule = spec(key)
        remaining = iter(menus[key])
        entries = {r: [] for r in ROLES}
        for (role, seed), indices in schedule.items():
            rows = {
                r["index"]: r
                for r in decode(ROLLS / key / "train" / f"{role}-{seed}.bin")
                if r["index"] in indices
            }
            for ix in indices:
                who, _, grid = next(remaining)
                r = rows[ix]
                if who != role or r["dtype"] != 10 or len(r["logits"]) != grid.shape[1]:
                    raise ValueError("changed menu")
                weights = reweight(weighted_pairs(grid, 0.8), r["logits"])
                if weights:
                    entries[role].append((r, weights))
        if next(remaining, None) is not None:
            raise ValueError("surplus menus")
        report[key] = {}
        for role, data in entries.items():
            a, b = [probe(data, detach=d) for d in (False, True)]
            if any(a[k] != b[k] for k in ("loss", "menus", "challenges", "mass")):
                raise ValueError("changed forward pass")
            report[key][role] = {"live": a, "detached": b}
    return report


def preflight(menus, fingerprint, *, output=OUT):
    if output != OUT:
        raise ValueError("unexpected probe output")
    profile = json.loads((output / "gradient-probe.json").read_text())
    if profile["rank_grid_sha256"] != fingerprint:
        raise ValueError("changed probe targets")
    report = focus(menus, fingerprint, output=output, target=CONTROL)
    if report != json.loads((CONTROL / "focus.json").read_text()):
        raise ValueError("unexpected ranking weights")
    return report


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    menus, sig = prepare_eight(output=CONTROL, boss_pool="mean_reuse")
    profile = measure(menus)
    save_once(
        OUT / "gradient-probe.json", {"rank_grid_sha256": sig, "batches": profile}
    )
    for group in ("live", "detached"):
        result = Counter()
        for batch in profile.values():
            for d in batch.values():
                result.update(d[group])
        print(group, result)
