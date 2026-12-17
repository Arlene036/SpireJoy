"""Isolate a frozen reference offset on matched fork margins."""

import fcntl
import json
import math
from pathlib import Path

from v914_run import check_matched
from v915_run import run
from v916_gaps import audit

OUT = Path("runs/v917")


def compare(before, after):
    if (
        before.get("relative_rank")
        or after.get("relative_rank") is not True
        or any(
            x.get("reward_spread")
            or not x.get("fixed_bias")
            or not x.get("tail")
            or x.get("build_block_lr_multiplier", 1.0) != 1.0
            or not x.get("fix_spread")
            for x in (before, after)
        )
    ):
        raise ValueError("incorrect relative ranking trial")
    check_matched(before, after)
    if before["epoch"] == 1:
        if not math.isclose(after["ranking"]["loss"], math.log(2), abs_tol=0.0002):
            raise ValueError("nonzero initial relative margin")
        if before["ranking"]["correct_before"] != after["ranking"]["correct_before"]:
            raise ValueError("raw ranking agreement changed at initialization")


if __name__ == "__main__":
    run(OUT, "V9.17", compare, relative_rank=True)
    target = OUT / "gaps.json"
    with (OUT / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not target.is_file():
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(audit(OUT), indent=2, allow_nan=False) + "\n")
            tmp.replace(target)
