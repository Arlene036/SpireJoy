"""Isolate the learning rate of Build block 4B and its output normalization."""

from pathlib import Path

from v914_run import check_matched
from v915_run import run

OUT = Path("runs/v916")
BLOCK_SCALE = 4.0


def compare(before, after):
    if (
        before.get("build_block_lr_multiplier", 1.0) != 1.0
        or after.get("build_block_lr_multiplier") != BLOCK_SCALE
        or any(
            x.get("reward_spread") or not x.get("fixed_bias") or not x.get("tail")
            for x in (before, after)
        )
    ):
        raise ValueError("incorrect Build block trial")
    check_matched(before, after)
    if before["epoch"] == 1:
        for key in ("joint_norm", "fork_norm", "pre_clip", "coef"):
            if abs(before["gradient"][key] - after["gradient"][key]) > 1e-5:
                raise ValueError("initial gradients do not match")


if __name__ == "__main__":
    run(OUT, "V9.16", compare, build_block_scale=BLOCK_SCALE)
