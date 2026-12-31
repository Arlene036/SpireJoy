"""Add the delayed Joy and no-ordering controls without changing earlier panel settings."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g116_play as main
from g65_play import Actor
from g116_play import BASE, TEST, file
from v8_collect import digest

__all__ = [
    "ARMS",
    "BASE",
    "CELLS",
    "COST",
    "FACTORS",
    "KEYS",
    "PAIRS",
    "SWAPS",
    "TEST",
    "file",
    "folder",
    "read",
    "settings",
    "stamp",
]
CELLS, COST, SWAPS, FACTORS = main.CELLS, main.COST, main.SWAPS, main.FACTORS
ARMS = main.ARMS | {
    "bridge": Actor("bridge", horizon="long"),
    "noorder": Actor("noorder", horizon="long"),
}
KEYS = (*main.KEYS, "bridge", "noorder")
PAIRS = main.PAIRS + [
    ("practice", "bridge"),
    ("bridge", "binary"),
    ("noorder", "control"),
    ("noorder", "full"),
]
MODEL = Path("runs/g115") / "bridge/practice/step128"


def folder(a):
    if a.arm == "noorder":
        return BASE / "ablation/control/step176"
    return MODEL if a.arm == "bridge" else main.folder(a)


def settings(k, h, s, audit=True):
    if k == "noorder":
        with patch.object(main, "folder", return_value=folder(ARMS[k])):
            return main.settings("control", h, s, audit)
    if k != "bridge":
        return main.settings(k, h, s, audit)
    with patch.object(main, "folder", return_value=MODEL):
        return main.settings("practice", h, s, audit)


def stamp(k):
    if k == "noorder":
        with patch.object(main, "folder", return_value=folder(ARMS[k])):
            src = main.stamp("control")
        src["code"][Path(__file__).name] = digest(Path(__file__))
        return dict(src, key=k, actor=ARMS[k]._asdict())
    if k != "bridge":
        return main.stamp(k)
    with patch.object(main, "folder", return_value=MODEL):
        src = main.stamp("practice")
    src["code"][Path(__file__).name] = digest(Path(__file__))
    return dict(src, key=k, actor=ARMS[k]._asdict())


def binding():
    return patch.multiple(
        runner, BASE=BASE, TEST=TEST, ARMS=ARMS, settings=settings, stamp=stamp
    )


def read(k):
    with binding():
        return runner.read(k)


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        runner.play(sys.argv[2] if len(sys.argv) > 2 else "bridge", int(sys.argv[1]))
