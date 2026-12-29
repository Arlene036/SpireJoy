"""Matched inference and off-policy diagnostics on disjoint seeds."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from v8_collect import digest

BASE = Path("runs/g88")
WEIGHTS = Path("runs/g86/full/step64")

PRE, STEPS = 64, 128
NEW = ("broad", "dense", "full")
OLD = ("binary", "middle", "repeat")
KEYS = (*NEW, *OLD)
TEST = [s + i for s in (218100000, 218300000, 218500000, 218700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="block") for k in KEYS},
    "base": Actor("base", horizon="block"),
    "off": Actor("full", graph=0, horizon="block"),
    "boost": Actor("full", graph=4, horizon="block"),
    "net": Actor("full", horizon="none"),
    "search": Actor("full", horizon="only"),
}


def home(k):
    if k in OLD:
        return Path("runs/g87") / ("full" if k == "repeat" else k)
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
    if k == "net":
        e["SPIRE_BLIND51"] = "0,4,30,110,130,150,33,4"
    if k == "search":
        c[2] = BASE / "zero/combat.e2ew"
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
                "g88_play.py",
                "g88_eval.py",
                "g82_schedule.py",
                "g74_mix.py",
                "g75_pilot.py",
                "g67_eval.py",
                "g76_play.py",
                "GRAPH88_PLAN.md",
            )
        },
    }
