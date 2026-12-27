"""Scratch 68 matched actors. No torch dependency for replay workers."""

from pathlib import Path

from g26_eval import STREAM
from g60_pilot import TEMP
from g65_play import BOOST, Actor
from g68_pilot import configured
from v8_collect import digest

BASE = Path("runs/g68")
TEST = [x + i for x in (177100000, 177300000, 177500000, 177700000) for i in range(250)]
ARMS = {
    **{k: Actor(k, horizon="robust") for k in ("full", "bare", "base", "win")},
    "wide": Actor("wide", horizon="wide"),
    "flat": Actor("full", horizon="wide"),
    "deep": Actor("wide", horizon="robust"),
    "off": Actor("full", graph=0, horizon="robust"),
    "boost": Actor("full", graph=4, horizon="robust"),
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
                "g68_play.py",
                "g68_eval.py",
                "g68_run.py",
                "g67_eval.py",
                "g68_pilot.py",
                "g68_mix.py",
                "g65_play.py",
                "g64_pilot.py",
                "g57_uid.py",
                "GRAPH68_PLAN.md",
            )
        },
    }
