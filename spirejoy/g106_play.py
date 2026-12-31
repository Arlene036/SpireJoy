"""Freeze the A10 panel for combat replay."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g98_play import route
from g101_screen import switch
from g102_play import configure
from g104_play import folder as earlier
from g104_play import home as prior
from g106_bank import BASE, TEST
from v8_collect import digest

__all__ = ["TEST"]
CELLS = ("control", "local", "full")
KEYS = ("binary", "practice", *CELLS)
COST = {"stock": "control", "saving": "full", "extra": "local"}
COLD = {f"cold_{k}_net": k for k in CELLS}
LOW = COST | COLD
ARMS = {
    **{k: Actor(k, horizon="long") for k in KEYS},
    **{k + "_net": Actor(k, horizon="none") for k in CELLS},
    **{k: Actor(v, horizon="long") for k, v in COST.items()},
    **{k: Actor(v, horizon="none") for k, v in COLD.items()},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
}
FACTORS = (("full", "local"), ("local", "control"))
PAIRS = [
    *FACTORS,
    ("full", "control"),
    ("full", "binary"),
    ("control", "binary"),
    ("full", "practice"),
    ("extra", "stock"),
    ("cold_full_net", "cold_local_net"),
    ("cold_full_net", "cold_control_net"),
    *((f"cold_{k}_net", f"{k}_net") for k in CELLS),
    ("practice", "binary"),
    ("full", "off"),
    ("boost", "full"),
    ("saving", "stock"),
    ("saving", "extra"),
    ("saving", "full"),
    ("stock", "control"),
    ("full_net", "control_net"),
    ("full_net", "local_net"),
    *((k, k + "_net") for k in CELLS),
]


def home(k):
    return prior(k) if k == "control" else BASE / k


def folder(a):
    return home(a.arm) / "step152" if a.arm in CELLS else earlier(a)


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    route(e, "fixed" if a.arm in CELLS else a.arm)
    if k in COST:
        switch(e, 35, 1001)
    if k in LOW:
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
            f: digest(Path(f))
            for f in (
                "GRAPH106_PLAN.md",
                "g106_play.py",
                "g106_eval.py",
                "g106_bank.py",
                "g104_play.py",
                "g102_play.py",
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
