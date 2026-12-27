"""Scratch 67 matched actors. No torch dependency for replay workers."""

from pathlib import Path

from g26_eval import STREAM
from g60_pilot import TEMP
from g65_play import BOOST, Actor, configured
from v8_collect import digest

BASE = Path("runs/g67")
TEST = [x + i for x in (175100000, 175300000, 175500000, 175700000) for i in range(250)]
ARMS = {
    **{k: Actor(k) for k in ("full", "win", "bare", "base", "joint", "free")},
    "off": Actor("full", graph=0),
    "boost": Actor("full", graph=4),
}


def folder(cfg):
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
                "g67_play.py",
                "g67_eval.py",
                "g67_run.py",
                "g65_eval.py",
                "g65_play.py",
                "g64_pilot.py",
                "g57_uid.py",
                "GRAPH67_PLAN.md",
            )
        },
    }
