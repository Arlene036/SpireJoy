"""Two-stage from scratch. Keep the fixed G90 Long sampler and joint update."""

import sys
from pathlib import Path
from unittest.mock import patch

import g90_train
from g87_schedule import FROZEN, curriculum
from g92_policy import Practice
from v8_collect import digest

BASE = Path("runs/g92")
PLAN = Path("results/graph92-plan.json.gz")
NEW = ("practice", "full")
parent = g90_train.sources


def sources(k):
    paths = ["GRAPH92_PLAN.md", "g92_policy.py", "g92_train.py", "g91_policy.py"]
    if k == "full":
        paths.extend(
            ["g92_reach.py", "g92_schedule.py", str(PLAN), str(BASE / "mine.jsonl")]
        )
    return {**parent(), **{p: digest(Path(p)) for p in paths}}


def run(k, n):
    if k not in NEW:
        raise ValueError(k)
    schedule = curriculum
    if k == "full":
        from g92_schedule import planned

        schedule = planned
    configure = g90_train.configure
    with patch.multiple(
        g90_train,
        Tutor=Practice,
        configure=lambda c, e, _: configure(c, e, "long"),
        curriculum=schedule,
        FROZEN=PLAN if k == "full" else FROZEN,
        sources=lambda: sources(k),
    ):
        g90_train.run(k, n, BASE / k)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
