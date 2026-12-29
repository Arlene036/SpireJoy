"""Matched inference and off-policy diagnostics on disjoint seeds."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from v8_collect import digest

BASE = Path("runs/g89")
WEIGHTS = Path("runs/g86/full/step64")

PRE, STEPS = 64, 128
NEW = ("self", "fade", "full")
OLD = ("binary", "dense")
KEYS = (*NEW, *OLD)
TEST = [s + i for s in (220100000, 220300000, 220500000, 220700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="block") for k in KEYS},
    "base": Actor("base", horizon="block"),
    "off": Actor("full", graph=0, horizon="block"),
    "boost": Actor("full", graph=4, horizon="block"),
    **{k + "_net": Actor(k, horizon="none") for k in ("dense", "self", "fade")},
    "net": Actor("full", horizon="none"),
    "search": Actor("full", horizon="only"),
}


def home(k):
    if k in OLD:
        return Path("runs/g87" if k == "binary" else "runs/g88") / k
    return BASE / k


def folder(cfg):
    if cfg.arm == "base":
        return WEIGHTS
    return home(cfg.arm) / f"step{STEPS}"


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    c, e = configured(
        folder(cfg), h, s, STREAM, "block", "unit", bool(cfg.graph), audit
    )
    if cfg.graph == 4:
        e["SPIRE_RELATION"] = "runs/g76/boost.json"
    if k.endswith("net"):
        e["SPIRE_BLIND51"] = "0,4,30,110,130,150,33,4"
    if k == "search":
        c[2] = Path("runs/g88") / "zero/combat.e2ew"
    return c, e


def stamp(k):
    cfg = ARMS[k]
    c, e = settings(k, "Silent", 0)
    return {
        "key": k,
        "source": digest(folder(cfg) / "scratch.pt"),
        "actor": cfg._asdict(),
        "sampler": {n: v for n, v in e.items() if n.startswith("SPIRE_")},
        "files": {
            str(p): digest(Path(p)) for p in (*c[:3], c[-1], e["SPIRE_RELATION"])
        },
        "code": {
            p: digest(Path(p))
            for p in (
                "g89_play.py",
                "g89_eval.py",
                "g82_schedule.py",
                "g74_mix.py",
                "g75_pilot.py",
                "g67_eval.py",
                "g76_play.py",
                "GRAPH89_PLAN.md",
            )
        },
    }
