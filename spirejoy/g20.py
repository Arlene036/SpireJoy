"""Load the pinned event parser before any simulation imports."""

import runpy
import sys

from g16_overlap import activate, check

if __name__ == "__main__":
    stage = sys.argv.pop(1)
    if stage not in (
        "data",
        "fit",
        "eval",
        "predict",
        "probe",
        "release",
        "suffix",
        "analysis",
        "generation",
    ):
        raise SystemExit(stage)
    check()
    activate()
    runpy.run_module("g20_" + stage, run_name="__main__")
