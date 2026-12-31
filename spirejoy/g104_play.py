"""Scratch 104 settings for both factors and the independent reference actors."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g101_screen import switch
from g102_play import configure
from g103_play import folder as previous
from g103_play import home as previous_home
from g104_screen import BASE, TEST
from v8_collect import digest

__all__ = ["TEST"]
CELLS = ("control", "private", "hard", "full")
KEYS = ("binary", "practice", *CELLS)
LOW = {"stock": "control", "saving": "full"}
ARMS = {
    **{k: Actor(k, horizon="long") for k in KEYS},
    **{k + "_net": Actor(k, horizon="none") for k in CELLS},
    **{k: Actor(v, horizon="long") for k, v in LOW.items()},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
}
FACTORS = (
    ("private", "control"),
    ("full", "hard"),
    ("hard", "control"),
    ("full", "private"),
)
PAIRS = [
    *FACTORS,
    *((a + "_net", b + "_net") for a, b in FACTORS),
    *((k, k + "_net") for k in CELLS),
    ("full", "control"),
    ("full", "binary"),
    ("practice", "binary"),
    ("full", "off"),
    ("boost", "full"),
    ("stock", "control"),
    ("saving", "full"),
    ("saving", "stock"),
]


def home(k):
    return previous_home(k) if k == "control" else BASE / k


def folder(a):
    return home(a.arm) / "step152" if a.arm in CELLS else previous(a)


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    route(e, "fixed" if a.arm in CELLS else a.arm)
    if k in LOW:
        switch(e, 35, 1001)
        e["SPIRE_FAMILIES60"] = "0.30,1,1"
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
        "files": {str(p): digest(Path(p)) for p in paths},
        "code": {
            s: digest(Path(s))
            for s in (
                "GRAPH104_PLAN.md",
                "g104_screen.py",
                "g104_play.py",
                "g104_eval.py",
                "g102_play.py",
                "g103_play.py",
                "g101_screen.py",
                "g98_play.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "g92_mix.py",
                "g76_play.py",
                "joyrm/settled30.py",
            )
        },
    }
