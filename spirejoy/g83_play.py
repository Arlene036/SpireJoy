"""Matched inference and off-policy diagnostics on disjoint seeds."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from v8_collect import digest

BASE = Path("runs/g83")
WEIGHTS = Path("runs/g80/full/step64")

PRE, STEPS = 64, 128
KEYS = ("strict", "full", "win", "bare")
TEST = [s + i for s in (208100000, 208300000, 208500000, 208700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="block") for k in KEYS},
    "base": Actor("base", horizon="block"),
    "prior": Actor("prior", horizon="block"),
    "off": Actor("full", graph=0, horizon="block"),
    "boost": Actor("full", graph=4, horizon="block"),
    "cold": Actor("full", mode="fight", horizon="block"),
    "sharpen": Actor("strict", mode="fight", horizon="block"),
}


def home(k):
    return BASE / k


def folder(cfg):
    if cfg.arm == "prior":
        return Path("runs/g82/strict/step128")
    if cfg.arm == "base":
        return WEIGHTS
    return home(cfg.arm) / f"step{STEPS}"


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    c, e = configured(
        folder(cfg), h, s, STREAM, cfg.horizon, "unit", bool(cfg.graph), audit
    )
    if cfg.graph == 4:
        e["SPIRE_RELATION"] = "runs/g76/boost.json"
    if cfg.mode == "fight":
        e["SPIRE_FAMILIES60"] = "0.3,1,1"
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
                "g83_play.py",
                "g83_eval.py",
                "g82_schedule.py",
                "g74_mix.py",
                "g75_pilot.py",
                "g67_eval.py",
                "g76_play.py",
                "GRAPH83_PLAN.md",
            )
        },
    }
