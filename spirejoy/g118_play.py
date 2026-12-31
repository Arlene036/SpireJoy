"""Paired A10 starts. Keep the search budget and inference temperature matched."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g117_play as prior
from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g102_play import configure
from g112_entries import tune
from g118_bank import BASE, TEST
from v8_collect import digest

REF = prior.REF
EXISTING = (*REF, "parent", "imitate")
NEW = ("terminal", "upstream", "joint")
SWAPS = {"build_only": ("joint", "parent"), "combat_only": ("parent", "joint")}
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*EXISTING, *NEW)},
    **{k: Actor(a, horizon="long") for k, (a, b) in SWAPS.items()},
    "off": Actor("joint", graph=0, horizon="long"),
    "boost": Actor("joint", graph=4, horizon="long"),
    "raw": Actor("joint", horizon="none"),
}
PAIRS = [
    ("practice", "binary"),
    ("practice", "bridge"),
    ("terminal", "parent"),
    ("upstream", "parent"),
    ("upstream", "terminal"),
    ("joint", "imitate"),
    ("joint", "parent"),
    ("joint", "upstream"),
    ("joint", "off"),
    ("boost", "joint"),
    ("joint", "raw"),
    ("build_only", "parent"),
    ("combat_only", "parent"),
]


def folder(a):
    if a.arm in EXISTING:
        return prior.folder(prior.ARMS[a.arm])
    if a.arm not in NEW:
        raise ValueError(a)
    return BASE / a.arm / "step200"


def settings(k, h, s, audit=True):
    a = ARMS[k]
    if k in EXISTING:
        c, e = prior.settings(k, h, s, audit)
    else:
        c, e = configured(
            folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit
        )
        configure(c, e, a.horizon)
        route(e, "fixed")
        if k in SWAPS:
            d, _ = settings(SWAPS[k][1], h, s, audit)
            c[2] = d[2]
        if a.graph == 4:
            e["SPIRE_RELATION"] = "runs/g76/boost.json"
    tune(e, "cold" if a.horizon == "none" else "saving")
    return c, e


def stamp(k):
    c, e = settings(k, "Silent", 0)
    files = [*c[:3], c[-1], e["SPIRE_RELATION"]]
    if "SPIRE_NAV53" in e:
        files.append(e["SPIRE_NAV53"])
    return {
        "key": k,
        "actor": ARMS[k]._asdict(),
        "source": digest(folder(ARMS[k]) / "scratch.pt"),
        "combat": digest(Path(c[2])),
        "files": {str(f): digest(Path(f)) for f in files},
        "sampler": {key: v for key, v in e.items() if key.startswith("SPIRE_")},
        "code": {
            f: digest(Path(f))
            for f in (
                "g118_play.py",
                "g118_bank.py",
                "GRAPH118_PLAN.md",
                "g117_play.py",
                "g112_entries.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "joyrm/settled30.py",
                "g92_mix.py",
            )
        },
    }


def binding():
    return patch.multiple(
        runner, BASE=BASE, ARMS=ARMS, TEST=TEST, settings=settings, stamp=stamp
    )


def file(k):
    return BASE / (k + ".jsonl")


def read(k):
    with binding():
        return runner.read(k)


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    with binding():
        for key in sys.argv[2:] or ARMS:
            runner.play(key, int(sys.argv[1]))
