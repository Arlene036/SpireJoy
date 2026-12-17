"""Post-fit diagnostic of rank saturation and movement on simulation comparisons."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from v8_model import pack, read_policy
from v9_collect import ROOT, digest, weights
from v9_data import load_parent
from v9_train import matched_scale
from v92_rank import stable_pairs
from v95_transfer import ARCHIVE
from v98_run import BLOCK, SOURCE
from v910_collect import SECOND
from v913_run import OUT as ROLLS
from v914_run import OUT as CONTROL


def gap_stats(rows):
    """Use equal pair counts for diagnosis, distinct from per-menu loss weights."""
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite reference, control and trial gaps")
    ref, a, b = x.T
    grad = np.exp(-np.logaddexp(0, ref))
    return {
        "pairs": len(ref),
        "reference_correct": int((ref > 0).sum()),
        "abs_reference_median": float(np.median(np.abs(ref))),
        "slope_below_one_percent": int((grad < 0.01).sum()),
        "slope_above_99_percent": int((grad > 0.99).sum()),
        "control_correct": int((a > 0).sum()),
        "trial_correct": int((b > 0).sum()),
        "trial_improved_vs_control": int((b > a).sum()),
        "median_trial_minus_control": float(np.median(b - a)),
        "control_positive_shift": int((a > ref).sum()),
        "trial_positive_shift": int((b > ref).sum()),
    }


@torch.no_grad()
def audit(out):
    if not (out / "complete").exists():
        raise ValueError("required frozen trial")
    expected = json.loads((out / "mean-transfer.json").read_text())
    table = json.loads((ROOT / "calibration.json").read_text())
    nets = [read_policy(weights(p / "V9")[0])[0].eval() for p in (CONTROL, out)]
    output = {}
    for name, folder, starts in (
        ("training", ROLLS / "A", BLOCK),
        ("training_B", ROLLS / "B", SECOND),
        ("historical_disjoint", ARCHIVE, None),
    ):
        base = folder / "train"
        cfg = json.loads((base / "config.json").read_text())
        if (
            cfg[2:4] != list(map(digest, weights(SOURCE)))
            or (starts is not None and cfg[4] != list(starts))
            or (starts is None and set(cfg[4]) & (set(BLOCK) | set(SECOND)))
        ):
            raise ValueError("invalid fork panel")
        by_role = defaultdict(list)
        for role, seed, roots in cfg[-1]:
            _, rows, _, grids = load_parent(
                (role, seed, base / f"{role}-{seed}.gz"), table, boss_pool="mean"
            )
            if set(roots) != set(grids) or seed not in cfg[4]:
                raise ValueError("invalid root")
            for index, grid in grids.items():
                pairs = stable_pairs(grid, 0.8)
                if not pairs:
                    continue
                row = rows[index]
                b = pack([row])
                ref = torch.tensor(row["logits"], dtype=torch.float64)
                scores = [ref]
                for net in nets:
                    z = net.policy(b)[0].double()
                    if torch.isfinite(z).sum() != len(ref):
                        raise ValueError("menu mismatch")
                    scores.append(matched_scale(z[: len(ref)], ref))
                for i, j in pairs:
                    by_role[role].append([float(x[i] - x[j]) for x in scores])
        output[name] = {who: gap_stats(rows) for who, rows in by_role.items()}
        for role, data in expected[name].items():
            actual = output[name][role]
            if (data["pairs"], data["before_correct"], data["after_correct"]) != (
                actual["pairs"],
                actual["control_correct"],
                actual["trial_correct"],
            ):
                raise ValueError("failed to reproduce comparison panel")
    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    torch.set_num_threads(1)
    result = audit(out)
    (out / "gaps.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)
