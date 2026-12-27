"""Scratch 66 matched actors. No torch dependency for replay workers."""

from pathlib import Path

from g26_eval import STREAM
from g60_pilot import TEMP
from g65_play import BOOST, Actor, configured
from g65_policy import path
from v8_collect import digest

BASE = Path("runs/g66")
TEST = [x + i for x in (173100000, 173300000, 173500000, 173700000) for i in range(250)]
ARMS = {
    **{
        k: Actor(k)
        for k in ("full", "win", "bare", "base", "aux", "win65", "broad", "bwin")
    },
    "off": Actor("full", graph=0),
    "boost": Actor("full", graph=4),
    "deep": Actor("full", horizon="two"),
}


def folder(cfg):
    if cfg.arm in ("aux", "win65"):
        return path({"aux": "full", "win65": "win"}[cfg.arm])
    if cfg.arm == "base":
        return BASE / "full/step64"
    return BASE / cfg.arm / "step160"


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    c, e = configured(
        folder(cfg), h, s, STREAM, cfg.horizon, cfg.mode, cfg.graph, audit
    )
    if cfg.graph == 4:
        e["SPIRE_RELATION"] = str(BOOST)
    return c, e


def stamp(k):
    cfg = ARMS[k]
    cmd, e = settings(k, "Silent", 0)
    files = [*cmd[:3], cmd[-1], Path(e["SPIRE_RELATION"])]
    return {
        "key": k,
        "source": digest(folder(cfg) / "scratch.pt"),
        "actor": cfg._asdict(),
        "search": list(TEMP[cfg.mode]),
        "files": {str(f): digest(f) for f in files},
        "code": {
            f: digest(Path(f))
            for f in (
                "g66_play.py",
                "g66_eval.py",
                "g66_run.py",
                "g65_eval.py",
                "g65_play.py",
                "g64_pilot.py",
                "g57_uid.py",
                "GRAPH66_PLAN.md",
            )
        },
    }
