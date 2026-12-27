"""Frozen actor controls with explicit inference temperatures."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM
from g60_pilot import TEMP, configure
from g62_policy import BASE, info, path
from v8_collect import digest


class Actor(NamedTuple):
    arm: str
    mode: str = "unit"
    graph: int = 1
    greedy: bool = False

    @property
    def planner(self):
        return True


ARMS = {
    **{k: Actor(k) for k in ("base", "win", "pure", "full", "joy", "open")},
    "off": Actor("full", graph=0),
    "boost": Actor("full", graph=4),
    "greedy": Actor("full", greedy=True),
    "topBase": Actor("base", greedy=True),
    "topOpen": Actor("open", greedy=True),
    "topPure": Actor("pure", greedy=True),
    "topWin": Actor("win", greedy=True),
    "topJoy": Actor("joy", greedy=True),
}
BOOST = BASE / "boost.json"


def prepare():
    old = json.loads((path("base") / "edges.json").read_text())
    new = json.dumps({"coefficients": [4 * x for x in old["coefficients"]]})
    if BOOST.exists() and BOOST.read_text() != new:
        raise ValueError("graph mismatch")
    BOOST.parent.mkdir(parents=True, exist_ok=True)
    BOOST.write_text(new)


def folder(cfg):
    return path(cfg.arm)


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    c, e = configure(folder(cfg), h, s, STREAM, cfg.mode, cfg.graph, audit)
    if cfg.graph == 4:
        e["SPIRE_RELATION"] = str(BOOST)
    if cfg.greedy:
        c[5] = "eval"
    return c, e


def stamp(k):
    cfg = ARMS[k]
    if cfg.arm != "base":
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
                "g62_eval.py",
                "g62_play.py",
                "g62_run.py",
                "g60_pilot.py",
                "g57_uid.py",
                "g16_overlap.py",
                "GRAPH62_PLAN.md",
            )
        },
    }


if __name__ == "__main__":
    prepare()
