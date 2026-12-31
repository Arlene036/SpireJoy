"""Hold the Focus curriculum, distillation data, PPO and search fixed."""

import sys
from pathlib import Path
from unittest.mock import patch

import g89_collect
import g110_train as base
import g112_train as focus
from g111_train import schedule
from joyrm import late115, settled30
from v8_collect import digest

BASE = Path("runs/g115")
RULES = {"control": settled30.evaluate, "full": late115.evaluate}
TEST = [s + i for s in (278100000, 278300000, 278500000, 278700000) for i in range(250)]


def sources(k):
    if k not in RULES:
        raise ValueError("unknown comparison")
    return focus.sources("local") | {
        p: digest(Path(p))
        for p in ("GRAPH115_PLAN.md", "g115_train.py", "joyrm/late115.py")
    }


def matched(k):
    plan = schedule("local")
    if set(TEST).intersection(t[1] for batch in plan for t in batch):
        raise ValueError("evaluation seed in training")
    return plan


def run(k, n):
    with (
        patch.multiple(
            base,
            BASE=BASE,
            schedule=matched,
            Tutor=focus.Tutor,
            archive=focus.archive,
            sources=sources,
        ),
        patch.object(g89_collect, "evaluate", RULES[k]),
    ):
        base.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
