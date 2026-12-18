"""Keep the matched ranking update on Build-only tensors, excluding the shared trunk."""

import json
import math
from pathlib import Path

from v914_run import check_matched
from v915_run import run
from v916_gaps import audit

OUT = Path("runs/v920")


def compare(before, after):
    check_matched(before, after)
    g = after["gradient"]
    if (
        before.get("private_rank")
        or after.get("private_rank") is not True
        or before["gradient"]["coef"] <= 0
        or not 0 < g["coef"] <= 0.2
        or g["blocked_tensors"] <= 0
        or g["retained_tensors"] <= 0
        or not 0 < g["private_rank_norm"] < g["fork_norm"]
        or not 0 < g["blocked_rank_norm"] < g["fork_norm"]
        or not math.isclose(
            math.hypot(g["private_rank_norm"], g["blocked_rank_norm"]),
            g["fork_norm"],
            rel_tol=1e-6,
        )
        or not math.isclose(
            g["coef"], min(0.2, g["joint_norm"] / (g["fork_norm"] + 1e-12))
        )
        or any(
            x.get("diagnostic_rank")
            or x.get("relative_rank")
            or x.get("confirmation_sha256")
            or x.get("reward_spread")
            or not x.get("fixed_bias")
            or not x.get("tail")
            or not x.get("fix_spread")
            or x.get("build_block_lr_multiplier", 1.0) != 1
            for x in (before, after)
        )
    ):
        raise ValueError("incorrect private ranking treatment")
    if after["epoch"] == 1:
        for part, keys in [
            ("gradient", ("joint_norm", "fork_norm", "cosine", "coef")),
            ("ranking", ("loss", "correct_before")),
        ]:
            for key in keys:
                if not math.isclose(
                    before[part][key], after[part][key], rel_tol=1e-4, abs_tol=1e-5
                ):
                    raise ValueError(
                        f"first update changed {part}.{key} before routing"
                    )


def finalize(out):
    target = out / "gaps.json"
    if not target.is_file():
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(audit(out), indent=2, allow_nan=False) + "\n")
        tmp.replace(target)


if __name__ == "__main__":
    run(OUT, "V9.20", compare, private_rank=True, finalize=finalize)
