"""Register the extra random-search training control with normal evaluation settings."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g122_play as main
from v8_collect import digest

BASE, TEST, REF, file = main.BASE, main.TEST, main.REF, main.file
EXTRA = ("varied",)
NEW = (*main.NEW, *EXTRA)
ARMS = {**main.ARMS, **{k: main.Actor(k, horizon="long") for k in EXTRA}}
PAIRS = [*main.PAIRS, ("varied", "sequence"), ("varied", "parent")]
original = main.folder


def gains(k):
    return [1000000] * 2 if k in EXTRA else main.gains(k)


def folder(a):
    if a.arm in EXTRA:
        return BASE / "random" / "sequence" / "step204"
    return original(a)


def settings(*args, **kwargs):
    with patch.multiple(main, ARMS=ARMS, folder=folder):
        return main.settings(*args, **kwargs)


def stamp(k):
    with patch.multiple(main, ARMS=ARMS, folder=folder):
        d = main.stamp(k)
    if k in EXTRA:
        for f in (Path(__file__), Path("GRAPH122_SALT.md")):
            d["code"][f.name] = digest(f)
    return d


def binding():
    return patch.multiple(
        main.runner, ARMS=ARMS, BASE=BASE, settings=settings, TEST=TEST, stamp=stamp
    )


def read(k):
    with binding():
        return main.runner.read(k)


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        main.runner.play("varied", int(sys.argv[1]))
