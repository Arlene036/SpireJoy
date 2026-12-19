"""Pin the independent terminal reader before trajectory imports."""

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
        "probe",
        "typed",
        "retest",
        "ablation",
    ):
        raise ValueError(stage)
    check()
    activate()
    runpy.run_module("g18_" + stage, run_name="__main__")
