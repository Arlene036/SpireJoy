"""Paired A10 runs from floor one and interventions on held combat entries."""

import sys
from pathlib import Path
from unittest.mock import patch

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

import g91_eval as runner
import g112_entries as entries
from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g102_play import configure
from g111_play import folder as earlier
from g112_entries import collect, tune
from g114_play import home as prior
from v8_collect import digest

BASE = Path("runs/g115")
TEST = [s + i for s in (278100000, 278300000, 278500000, 278700000) for i in range(250)]
CELLS = ("control", "local", "full")
KEYS = ("binary", "practice", "parent", *CELLS)
COST = {"save_focus": "local", "saving": "full"}
SWAPS = {}
ARMS = {
    **{k: Actor(k, horizon="long") for k in KEYS},
    **{k + "_net": Actor(k, horizon="none") for k in CELLS},
    **{k: Actor(src, horizon="long") for k, src in COST.items()},
    **{k: Actor(a, horizon="long") for k, (a, _) in SWAPS.items()},
    "off": Actor("full", horizon="long", graph=0),
    "boost": Actor("full", horizon="long", graph=4),
}
HOLD = (*CELLS, *(k + "_net" for k in CELLS), *SWAPS, "save_focus", "saving")
FACTORS = (("local", "control"), ("full", "local"))
PAIRS = [
    *FACTORS,
    ("full", "control"),
    ("full", "parent"),
    ("full", "binary"),
    ("practice", "binary"),
    ("local_net", "control_net"),
    ("full_net", "local_net"),
    ("full_net", "control_net"),
    ("saving", "save_focus"),
    ("full", "off"),
    ("boost", "full"),
    *((k, k + "_net") for k in CELLS),
    *((k, v) for k, v in COST.items()),
]


def home(k):
    return prior(k) if k == "local" else BASE / k


def folder(a):
    return home(a.arm) / "step176" if a.arm in CELLS else earlier(a)


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    route(e, "fixed" if a.arm in (*CELLS, "parent") else a.arm)
    if k in COST:
        tune(e, "saving")
    if k in SWAPS:
        c[2] = folder(ARMS[SWAPS[k][1]]) / "combat.e2ew"
    if a.graph == 4:
        e["SPIRE_RELATION"] = "runs/g76/boost.json"
    return c, e


def stamp(k):
    a = ARMS[k]
    c, e = settings(k, "Silent", 0)
    paths = [*c[:3], c[-1], e["SPIRE_RELATION"]]
    if "SPIRE_NAV53" in e:
        paths.append(e["SPIRE_NAV53"])
    return {
        "key": k,
        "actor": a._asdict(),
        "source": digest(folder(a) / "scratch.pt"),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
        "files": {str(f): digest(Path(f)) for f in paths},
        "code": {
            f: digest(Path(f))
            for f in (
                "GRAPH115_PLAN.md",
                "g115_train.py",
                "g115_play.py",
                "joyrm/late115.py",
                "GRAPH114_PLAN.md",
                "g114_bank.py",
                "g114_play.py",
                "g114_train.py",
                "g113_play.py",
                "g113_bank.py",
                "g113_train.py",
                "g112_bank.py",
                "g112_entries.py",
                "g112_train.py",
                "g112_play.py",
                "g111_play.py",
                "g111_rescue.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "g92_mix.py",
                "g76_play.py",
                "joyrm/settled30.py",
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


def held(k, workers=None):
    with patch.object(entries, "BASE", BASE):
        return collect("hold", k, workers, settings, stamp(k))


if __name__ == "__mp_main__":
    binding().start()
elif __name__ == "__main__":
    mode, n = sys.argv[1:3]
    with binding():
        if mode == "test":
            for k in sys.argv[3:] or ARMS:
                runner.play(k, int(n))
        elif mode == "hold":
            for k in sys.argv[3:] or HOLD:
                held(k, int(n))
        else:
            raise ValueError("unknown mode")
