"""Matched inference and off-policy diagnostics on disjoint seeds."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g76_play import configured
from v8_collect import digest

BASE = Path("runs/g85")
WEIGHTS = Path("runs/g85/rank/step64")

PRE, STEPS = 64, 128
KEYS = ("strict", "full", "win", "rank", "flat", "late")
TEST = [s + i for s in (212100000, 212300000, 212500000, 212700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="block") for k in KEYS},
    "base": Actor("base", horizon="block"),
    "control": Actor("strict", graph=0, horizon="block"),
    "off": Actor("rank", graph=0, horizon="block"),
    "boost": Actor("rank", graph=4, horizon="block"),
    "cold": Actor("rank", mode="fight", horizon="block"),
    "sharpen": Actor("strict", mode="fight", horizon="block"),
}


def home(k):
    if k == "full":
        return Path("runs/g84/full")
    return (Path("runs/g83") if k in ("strict", "win") else BASE) / k


def folder(cfg):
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
                "g85_play.py",
                "g85_eval.py",
                "g82_schedule.py",
                "g74_mix.py",
                "g75_pilot.py",
                "g67_eval.py",
                "g76_play.py",
                "GRAPH85_PLAN.md",
            )
        },
    }
