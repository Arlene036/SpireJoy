"""Matched inference and off-policy diagnostics on disjoint seeds."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from g90_mix import configure
from v8_collect import digest

BASE = Path("runs/g90")
WEIGHTS = Path("runs/g86/full/step64")

PRE, STEPS = 64, 128
NEW = ("long", "full")
OLD = ("binary", "prior")
KEYS = (*NEW, *OLD)
TEST = [s + i for s in (222100000, 222300000, 222500000, 222700000) for i in range(250)]
ARMS = {
    "prior": Actor("prior", horizon="old"),
    "prior_long": Actor("prior", horizon="long"),
    "prior_soft": Actor("prior", horizon="soft"),
    "prior_both": Actor("prior", horizon="both"),
    "binary": Actor("binary", horizon="old"),
    "matched": Actor("binary", horizon="both"),
    "base": Actor("base", horizon="old"),
    "long": Actor("long", horizon="long"),
    "full": Actor("full", horizon="both"),
    "old": Actor("full", horizon="old"),
    "off": Actor("full", graph=0, horizon="both"),
    "boost": Actor("full", graph=4, horizon="both"),
    **{k + "_net": Actor(k, horizon="none") for k in ("prior", "long")},
    "net": Actor("full", horizon="none"),
    "search": Actor("full", horizon="both"),
}


def home(k):
    if k == "prior":
        return Path("runs/g89/full")
    if k == "binary":
        return Path("runs/g87/binary")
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
    configure(c, e, "old" if k.endswith("net") else cfg.horizon)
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
                "g90_play.py",
                "g90_eval.py",
                "g82_schedule.py",
                "g74_mix.py",
                "g90_mix.py",
                "g75_pilot.py",
                "g67_eval.py",
                "g76_play.py",
                "GRAPH90_PLAN.md",
            )
        },
    }
