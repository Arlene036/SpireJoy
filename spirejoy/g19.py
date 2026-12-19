"""Pin the independent terminal reader before trajectory imports."""

import runpy
import sys

from g16_overlap import activate, check

if __name__ == "__main__":
    stage = sys.argv.pop(1)
    if stage not in (
        "fit",
        "eval",
        "release",
        "probe",
        "audit",
        "transfer",
        "weight",
        "mixer",
        "follow",
    ):
        raise ValueError(stage)
    check()
    activate()
    runpy.run_module("g19_" + stage, run_name="__main__")
