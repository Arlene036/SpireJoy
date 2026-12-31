"""Change only the search used for assisted online samples. Keep archived replay fixed."""

import sys
from pathlib import Path
from unittest.mock import patch

import g102_train as trainer
from g102_play import configure as legacy
from g102_schedule import schedule
from g106_train import Replay, archive, original_route
from g106_train import sources as fixed
from g107_dev import BASE, TEST, variant
from g107_runner import BIN
from v8_collect import digest

MODES = {"local": 47, "full": 48}


def sources(k):
    if k not in MODES:
        raise ValueError(k)
    return fixed("full") | {
        str(p): digest(Path(p))
        for p in (
            BIN,
            "g107_runner.py",
            "g107_dev.py",
            "g107_train.py",
            "GRAPH107_PLAN.md",
        )
    }


def fit(k, n):
    mode = MODES[k]

    def configure(c, e, horizon):
        legacy(c, e, horizon)
        variant(c, e, mode, 65)

    with (
        patch.object(Replay, "pool", archive(), create=True),
        patch.multiple(
            trainer,
            BASE=BASE,
            TEST=TEST,
            NEW=tuple(MODES),
            configure=configure,
            route=lambda e, _: original_route(e, "full"),
            schedule=lambda _: schedule("full"),
            Practice=Replay,
            sources=sources,
        ),
    ):
        trainer.run(k, n)


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]))
