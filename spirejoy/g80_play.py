"""Scratch 80. Matched search switches."""

from pathlib import Path

from g26_eval import STREAM
from g65_play import Actor
from g80_safe import configured
from v8_collect import digest

PARENT = Path("runs/g76")
BASE = Path("runs/g80")
PRE = 64
STEPS = 128
KEYS = ("full", "strict", "win", "bare")
TEST = [s + i for s in (201100000, 201300000, 201500000, 201700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="safe") for k in KEYS},
    "base": Actor("base", horizon="safe"),
    "boost": Actor("full", graph=4, horizon="safe"),
    "off": Actor("full", graph=0, horizon="safe"),
    "restore": Actor("strict", horizon="old"),
    "bridge": Actor("bridge", horizon="old"),
    "rerank": Actor("prior", horizon="safe"),
    "cold": Actor("full", mode="fight", horizon="safe"),
    "sharpen": Actor("strict", mode="fight", horizon="safe"),
    "prior": Actor("prior", horizon="old"),
}


def home(k):
    return (BASE if k in KEYS else PARENT) / k


def folder(cfg):
    if cfg.arm in ("prior", "bridge"):
        return (
            Path("runs/g79") / ("strict" if cfg.arm == "prior" else "full") / "step128"
        )
    if cfg.arm == "base":
        return BASE / "full/step64"
    return home(cfg.arm) / f"step{STEPS}"


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    cmd, env = configured(
        folder(cfg), h, s, STREAM, cfg.horizon, "unit", bool(cfg.graph), audit
    )
    if cfg.graph == 4:
        env["SPIRE_RELATION"] = str(PARENT / "boost.json")
    if cfg.mode == "fight":
        env["SPIRE_FAMILIES60"] = "0.3,1,1"
    return cmd, env


def stamp(k):
    cfg = ARMS[k]
    c, e = settings(k, "Silent", 0)
    return {
        "key": k,
        "source": digest(folder(cfg) / "scratch.pt"),
        "actor": cfg._asdict(),
        "sampler": {key: value for key, value in e.items() if key.startswith("SPIRE_")},
        "files": {
            str(p): digest(Path(p))
            for p in [
                *c[:3],
                c[-1],
                e["SPIRE_RELATION"],
                *([e["SPIRE_TAKE74"]] if "SPIRE_TAKE74" in e else []),
            ]
        },
        "code": {
            p: digest(Path(p))
            for p in (
                "g80_play.py",
                "g80_safe.py",
                "g80_mix.py",
                "g80_search.py",
                "g74_mix.py",
                "g75_pilot.py",
                "g74_model.py",
                "g69_play.py",
                "g70_pilot.py",
                "g70_mix.py",
                "g80_eval.py",
                "g69_mix.py",
                "g68_pilot.py",
                "g67_eval.py",
                "g57_uid.py",
                "GRAPH80_PLAN.md",
            )
        },
    }
