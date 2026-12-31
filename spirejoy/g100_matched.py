"""Replace only the stage-one checkpoint of Practice, including its optimizer state."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g100_play as suite
from g100_init import ROOT
from g100_play import BASE, TEST
from v8_collect import digest

NAME = "warm_control"
ARMS = {NAME: suite.ARMS["practice"]}


def settings(k, h, s, audit=True):
    if k != NAME:
        raise ValueError(k)
    with patch.object(suite, "folder", lambda _: ROOT / "step128"):
        return suite.settings("practice", h, s, audit)


def stamp(k):
    if k != NAME:
        raise ValueError(k)
    with patch.object(suite, "folder", lambda _: ROOT / "step128"):
        meta = suite.stamp("practice")
    meta["code"]["g100_matched.py"] = digest(Path(__file__))
    return dict(meta, key=k, training=digest(ROOT / "complete.json"))


def binding():
    return patch.multiple(
        runner, BASE=BASE, ARMS=ARMS, TEST=TEST, settings=settings, stamp=stamp
    )


def read():
    with binding():
        return runner.read(NAME)


def checkpoint():
    c, e = settings(NAME, "Silent", TEST[0], False)
    return {NAME: (c, e, read())}


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        runner.play(NAME, int(sys.argv[1]))
