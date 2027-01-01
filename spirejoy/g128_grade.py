"""Apply frozen policy, action opportunity and fixed-menu diagnostics to the new arms."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g125_opportunity as opportunity
import g128_play as play
from g26_eval import encode
from v8_collect import digest


def scope():
    return patch.multiple(
        opportunity, settings=play.settings, read=play.read, file=play.file
    )


def opportunities(n):
    with scope(), ProcessPoolExecutor(n) as pool:
        results = {k: opportunity.report(k, pool) for k in ("parent", *play.NEW)}
    results["code"] = {
        f: digest(Path(f))
        for f in (
            "g128_grade.py",
            "g125_opportunity.py",
            "g124_opportunity.py",
            "g128_play.py",
        )
    }
    return results


if __name__ == "__mp_main__":
    scope().start()
elif __name__ == "__main__":
    Path("results/graph128-opportunity.json").write_text(
        encode(opportunities(int(sys.argv[1]))) + "\n"
    )
