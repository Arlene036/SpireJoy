"""Use the standard mean JoyRM on every held-out run, including the exploratory arm."""

import sys
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from pathlib import Path

import g91_eval as runner
import g105_play as core
from g65_play import Actor
from g105_bank import BASE, TEST
from g105_eval import read as primary
from v8_collect import digest

EXTRA = {
    "banked": Actor("banked", horizon="long"),
    "banked_net": Actor("banked", horizon="none"),
}
ARMS = core.ARMS | EXTRA
CELLS = (*core.CELLS, "banked")
KEYS = (*core.KEYS, "banked")
PAIRS = [
    *core.PAIRS,
    ("banked", "full"),
    ("banked", "control"),
    ("banked", "banked_net"),
    ("banked_net", "full_net"),
]


def folder(a):
    return BASE / "banked" / "step152" if a.arm == "banked" else core.folder(a)


def settings(k, h, s, audit=True):
    if k not in EXTRA:
        return core.settings(k, h, s, audit)
    a = EXTRA[k]
    c, e = core.configured(folder(a), h, s, core.STREAM, "block", "unit", True, audit)
    core.configure(c, e, a.horizon)
    core.route(e, "fixed")
    return c, e


def stamp(k):
    if k not in EXTRA:
        return core.stamp(k)
    c, e = settings(k, "Silent", 0)
    paths = [*c[:3], c[-1], e["SPIRE_RELATION"], e["SPIRE_NAV53"]]
    return {
        "key": k,
        "actor": EXTRA[k]._asdict(),
        "source": digest(folder(EXTRA[k]) / "scratch.pt"),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
        "files": {str(p): digest(Path(p)) for p in paths},
        "code": core.stamp("control")["code"],
        "exploratory": digest(Path(__file__)),
    }


def binding():
    return patch.multiple(
        runner, BASE=BASE, ARMS=EXTRA, TEST=TEST, settings=settings, stamp=stamp
    )


def read(k):
    if k not in EXTRA:
        return primary(k)
    with binding():
        return runner.read(k)


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for k in sys.argv[2:]:
            if k not in EXTRA:
                raise ValueError(k)
            runner.play(k, int(sys.argv[1]))
