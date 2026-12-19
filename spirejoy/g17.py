"""Run only the specified Graph 17 stages with the pinned UID-safe JoyRM reader."""

import runpy
import sys

from g16_overlap import activate, check

if __name__ == "__main__":
    stage = sys.argv.pop(1)
    if stage not in (
        "data",
        "fit",
        "eval",
        "release",
        "audit",
        "dose",
        "refresh",
        "repeat",
    ):
        raise ValueError(stage)
    check()
    activate()
    runpy.run_module("g17_" + stage, run_name="__main__")
