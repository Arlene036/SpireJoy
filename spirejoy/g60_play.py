"""Frozen actor controls with explicit inference temperatures."""

from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM
from g60_pilot import TEMP, configure
from g60_policy import info, path, prior, source
from v8_collect import digest


class Actor(NamedTuple):
    arm: str
    mode: str = "unit"
    graph: bool = True
    greedy: bool = False

    @property
    def planner(self):
        return True


ARMS = {
    "win": Actor("victory"),
    "topWin": Actor("victory", greedy=True),
    "winMixed": Actor("victory", "all"),
    "base": Actor("base"),
    "course": Actor("course"),
    "topCourse": Actor("course", greedy=True),
    "local": Actor("local"),
    "temp": Actor("temp"),
    "warm": Actor("temp", "all"),
    "full": Actor("joint"),
    "off": Actor("joint", graph=False),
    "mixed": Actor("joint", "all"),
    "fight": Actor("joint", "fight"),
    "draft": Actor("joint", "draft"),
    "route": Actor("joint", "route"),
    "greedy": Actor("joint", greedy=True),
}


def folder(cfg):
    return source("course") if cfg.arm == "base" else path(cfg.arm)


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    c, e = configure(folder(cfg), h, s, STREAM, cfg.mode, cfg.graph, audit)
    if cfg.greedy:
        c[5] = "eval"
    return c, e


def stamp(k):
    cfg = ARMS[k]
    if cfg.arm == "base":
        prior("course")
    else:
        info(cfg.arm)
    cmd, e = settings(k, "Silent", 0)
    files = [*cmd[:3], cmd[-1], Path(e["SPIRE_RELATION"])]
    return {
        "key": k,
        "source": digest(folder(cfg).parent / "training.json"),
        "actor": cfg._asdict(),
        "search": list(TEMP[cfg.mode]),
        "files": {str(f): digest(f) for f in files},
        "code": {
            f: digest(Path(f))
            for f in (
                "g60_eval.py",
                "g60_play.py",
                "g60_run.py",
                "g60_pilot.py",
                "g57_uid.py",
                "g16_overlap.py",
                "GRAPH60_PLAN.md",
            )
        },
    }
