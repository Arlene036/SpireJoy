"""Matched route, combat and graph ablations for Scratch 97."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g92_mix import configure
from v8_collect import digest

BASE = Path("runs/g97")
TEST = [s + i for s in (237100000, 237300000, 237500000, 237700000) for i in range(250)]
PARENT = Path("runs/g92/practice")
CONTROLS = {
    "binary": Path("runs/g87/binary"),
    "practice": PARENT,
    "base": Path("runs/g86/pre_j"),
}
NEW = ("more", "full")
KEYS = ("binary", "practice", "terminal", "assist", "more", "full")
NAV = {
    "terminal": ("terminal", "9,15"),
    "map": ("bridge", "9"),
    "camp": ("bridge", "15"),
    "assist": ("bridge", "9,15"),
    "full": ("bridge", "9,15"),
    "more": ("practice", "9,15"),
}
ARMS = {
    **{k: Actor(k, horizon="long") for k in (*KEYS, "map", "camp", "base")},
    "off": Actor("full", graph=0, horizon="long"),
    "boost": Actor("full", graph=4, horizon="long"),
    "full_net": Actor("full", horizon="none"),
}
PAIRS = [
    ("full", "more"),
    ("full", "assist"),
    ("full", "practice"),
    ("full", "binary"),
    ("full", "off"),
    ("boost", "full"),
    ("full", "full_net"),
    ("assist", "practice"),
    ("assist", "terminal"),
    ("terminal", "practice"),
    ("map", "practice"),
    ("camp", "practice"),
    ("assist", "map"),
    ("more", "practice"),
]


def home(k):
    return BASE / k if k in NEW else CONTROLS.get(k, PARENT)


def folder(cfg):
    k = cfg.arm
    return home(k) / ("step152" if k in NEW else "step64" if k == "base" else "step128")


def navdir(k):
    target = NAV[k][0]
    return PARENT / "step128" if target == "practice" else BASE / ("nav_" + target)


def route(e, k):
    if k in NAV:
        e.update(SPIRE_KIND53=NAV[k][1], SPIRE_NAV53=str(navdir(k) / "build.e2ew"))


def settings(k, h, s, audit=True):
    a = ARMS[k]
    c, e = configured(folder(a), h, s, STREAM, "block", "unit", bool(a.graph), audit)
    configure(c, e, a.horizon)
    route(e, a.arm)
    if a.graph == 4:
        e["SPIRE_RELATION"] = "runs/g76/boost.json"
    return c, e


def stamp(k):
    a = ARMS[k]
    c, e = settings(k, "Silent", 0)
    files = [*c[:3], c[-1], e["SPIRE_RELATION"]]
    if "SPIRE_NAV53" in e:
        files.append(e["SPIRE_NAV53"])
    return {
        "key": k,
        "actor": a._asdict(),
        "source": digest(folder(a) / "scratch.pt"),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
        "files": {str(p): digest(Path(p)) for p in files},
        "code": {
            s: digest(Path(s))
            for s in (
                "g97_play.py",
                "g97_eval.py",
                "g91_eval.py",
                "g67_eval.py",
                "g57_uid.py",
                "g92_mix.py",
                "g76_play.py",
                "joyrm/settled30.py",
                "GRAPH97_PLAN.md",
            )
        },
    }
