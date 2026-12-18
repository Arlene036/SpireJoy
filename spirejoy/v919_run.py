"""Match V9.14 while retaining forked rollouts but excluding the ranking gradient."""

import fcntl
import json
import math
from pathlib import Path

from v914_run import check_matched
from v915_run import run
from v916_gaps import audit

OUT = Path("runs/v919")


def compare(before, after):
    check_matched(before, after)
    if (
        before.get("diagnostic_rank")
        or after.get("diagnostic_rank") is not True
        or before["gradient"]["coef"] <= 0
        or after["gradient"]["coef"] != 0
        or after["gradient"]["fork_norm"] <= 0
        or any(
            x.get("relative_rank")
            or x.get("confirmation_sha256")
            or x.get("reward_spread")
            or not x.get("fixed_bias")
            or not x.get("tail")
            or not x.get("fix_spread")
            or x.get("build_block_lr_multiplier", 1.0) != 1
            for x in (before, after)
        )
    ):
        raise ValueError("incorrect diagnostic rank treatment")
    if after["epoch"] == 1:
        for part, keys in [
            ("gradient", ("joint_norm", "fork_norm", "cosine")),
            ("ranking", ("loss", "correct_before")),
        ]:
            for key in keys:
                if not math.isclose(
                    before[part][key], after[part][key], rel_tol=1e-4, abs_tol=1e-5
                ):
                    raise ValueError(
                        f"first update changed {part}.{key} before merging"
                    )


if __name__ == "__main__":
    run(OUT, "V9.19", compare, diagnostic_rank=True)
    target = OUT / "gaps.json"
    with (OUT / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not target.is_file():
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(audit(OUT), indent=2, allow_nan=False) + "\n")
            tmp.replace(target)
