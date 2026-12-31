"""Isolate the stage-one checkpoint with exactly the Practice stage-two procedure."""

import sys
from pathlib import Path
from unittest.mock import patch

from v8_collect import digest

ROOT = Path("runs/g100/warm_control")


def sources():
    import g92_train

    return g92_train.sources("practice") | {"g100_init.py": digest(Path(__file__))}


def run(n):
    import g86_warm
    import g90_train
    import g92_train

    configure = g90_train.configure
    # Use the same scratch seed with W-only pretraining. No learning signal in those
    # batches, so this is also the random-initialization control for stage two.
    with patch.multiple(
        g90_train,
        resume=lambda _: g86_warm.resume(True),
        folder=lambda _: g86_warm.folder(True),
        Tutor=g92_train.Practice,
        configure=lambda c, e, _: configure(c, e, "long"),
        sources=sources,
    ):
        g90_train.run("warm_control", n, ROOT)


if __name__ == "__main__":
    run(int(sys.argv[1]))
