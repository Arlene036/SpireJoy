"""Cross the build and combat towers with matched starts."""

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
from g102_play import BASE as PRIOR
from v8_collect import digest

__all__ = ["TEST"]
BASE = Path("runs/g103")
TEST = [s + i for s in (254100000, 254300000, 254500000, 254700000) for i in range(250)]
NEW = ("full", "peak")
KEYS = ("binary", "practice", "fixed", "control", *NEW)
COLD = {"reserve": "fixed", "saving": "full", "stock": "control"}
SWAPS = {"combat": ("control", "full"), "build": ("full", "control")}
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*KEYS, "joy64", "win64", "warm_control")},
    **{k: Actor(v, horizon="long") for k, v in COLD.items()},
    **{k + "_net": Actor(k, horizon="none") for k in ("control", "full")},
    **{k: Actor(b, horizon="long") for k, (b, c) in SWAPS.items()},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
}
PAIRS = [
    ("joy64", "win64"),
    ("practice", "binary"),
    ("practice", "warm_control"),
    ("control", "fixed"),
    ("full", "control"),
    ("peak", "control"),
    ("full", "peak"),
    ("full", "binary"),
    ("full", "fixed"),
    ("full", "off"),
    ("boost", "full"),
    ("stock", "control"),
    ("saving", "full"),
    ("saving", "stock"),
    ("saving", "reserve"),
    ("full_net", "control_net"),
    ("full", "full_net"),
    ("build", "control"),
    ("combat", "control"),
    ("full", "build"),
    ("full", "combat"),
]


def configure(c, e, mode):
    original(c, e, mode)
    c[0] = BIN


def home(k):
    return PRIOR / "full" if k == "control" else BASE / k


def folder(a):
    if a.arm == "warm_control":
        return CONTROL / "step128"
    if a.arm in PATHS:
        return PATHS[a.arm]
    return home(a.arm) / "step152" if a.arm in (*NEW, "control") else previous(a)


def route(e, k):
    if k not in PATHS and k != "warm_control":
        routing(e, "fixed" if k in (*NEW, "control") else k)
    else:
        e["SPIRE_COPIES98"] = "0"


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    if k in SWAPS:
        c[2] = home(SWAPS[k][1]) / "step152" / "combat.e2ew"
    route(e, a.arm)
    if k in tuple(COLD):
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
                "g103_play.py",
                "joyrm/paired103.py",
                "g102_schedule.py",
                "g103_eval.py",
                "g101_runner.py",
                "g101_screen.py",
                "GRAPH103_PLAN.md",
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
