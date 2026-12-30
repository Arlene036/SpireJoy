"""Additional checkpoint controls for the same openings, graph and search settings."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g98_play as suite
from g26_eval import identity
from g65_play import Actor
from g97_play import CONTROLS
from v8_collect import digest

PATHS = {
    "start": CONTROLS["base"] / "step0",
    "joy64": CONTROLS["base"] / "step64",
    "win64": CONTROLS["binary"] / "step64",
}
ARMS = {k: Actor(k, horizon="long") for k in PATHS}


def folder(cfg):
    return PATHS[cfg.arm]


def settings(k, h, s, audit=True):
    with patch.multiple(suite, folder=folder, ARMS=ARMS):
        return suite.settings(k, h, s, audit)


def stamp(k):
    with patch.multiple(suite, folder=folder, ARMS=ARMS):
        result = suite.stamp(k)
    result["code"][Path(__file__).name] = digest(Path(__file__))
    result["weights"] = identity(PATHS[k])
    return result


def binding():
    return patch.multiple(
        runner,
        BASE=suite.BASE,
        ARMS=ARMS,
        TEST=suite.TEST,
        settings=settings,
        stamp=stamp,
    )


def read(k):
    with binding():
        return runner.read(k)


def checkpoints():
    return {k: (*settings(k, "Silent", suite.TEST[0], False), read(k)) for k in ARMS}


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in PATHS:
            runner.play(k, int(sys.argv[1]))
