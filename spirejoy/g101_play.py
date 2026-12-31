"""Cross the training and evaluation search rules with matched starts."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import configure as original
from g98_play import folder as previous
from g98_play import route as routing
from g98_stages import PATHS
from g100_init import ROOT as CONTROL
from g101_runner import BIN
from g101_screen import switch
from v8_collect import digest

BASE = Path("runs/g101")
TEST = [s + i for s in (249100000, 249300000, 249500000, 249700000) for i in range(250)]
NEW = ("full",)
KEYS = ("binary", "practice", "fixed", *NEW)
COLD = {"cold": "fixed", "chill": "full", "reserve": "fixed"}
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*KEYS, "joy64", "win64")},
    **{
        k: Actor(v, horizon="long")
        for k, v in (
            COLD | {"trial": "fixed", "back": "full", "pure": "binary"}
        ).items()
    },
    **{k + "_net": Actor(k, horizon="none") for k in ("fixed", "full")},
    "warm_control": Actor("warm_control", horizon="long"),
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
}
TREAT = {"trial", "full", "chill", "off", "boost", "pure"}
PAIRS = [
    ("joy64", "win64"),
    ("practice", "binary"),
    ("practice", "warm_control"),
    ("full", "pure"),
    ("pure", "binary"),
    ("full", "fixed"),
    ("full", "trial"),
    ("trial", "fixed"),
    ("back", "fixed"),
    ("full", "back"),
    ("chill", "full"),
    ("chill", "cold"),
    ("reserve", "cold"),
    ("full_net", "fixed_net"),
    ("full", "full_net"),
    ("full", "off"),
    ("boost", "full"),
]
MODE = 44
COST = 130


def configure(c, e, mode):
    original(c, e, mode)
    c[0] = BIN
    if mode != "none":
        switch(e, MODE, COST)


def home(k):
    return BASE / k


def folder(a):
    if a.arm == "warm_control":
        return CONTROL / "step128"
    if a.arm in PATHS:
        return PATHS[a.arm]
    return home(a.arm) / "step152" if a.arm in NEW else previous(a)


def route(e, k):
    if k not in PATHS and k != "warm_control":
        routing(e, "fixed" if k in NEW else k)
    else:
        e["SPIRE_COPIES98"] = "0"


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    if k in TREAT:
        configure(c, e, a.horizon)
    else:
        original(c, e, a.horizon)
        c[0] = BIN
    route(e, a.arm)
    if k == "reserve":
        switch(e, 35, 1001)
    if k in COLD:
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
                "g101_play.py",
                "g101_eval.py",
                "g101_runner.py",
                "g101_screen.py",
                "GRAPH101_PLAN.md",
                "g98_play.py",
                "g98_runner.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "g92_mix.py",
                "g76_play.py",
                "joyrm/settled30.py",
            )
        },
    }
