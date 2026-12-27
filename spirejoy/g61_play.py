"""Frozen actor controls with explicit inference temperatures."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM
from g60_pilot import TEMP, configure
from g61_policy import BASE, incoming, info, path, prior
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
    "win": Actor("victory"),
    "base": Actor("base"),
    "ppo": Actor("ppo"),
    "flat": Actor("flat"),
    "full": Actor("value"),
    "off": Actor("value", graph=0),
    "boost": Actor("value", graph=4),
    "topWin": Actor("victory", greedy=True),
    "topBase": Actor("base", greedy=True),
    "topPPO": Actor("ppo", greedy=True),
    "topFlat": Actor("flat", greedy=True),
    "greedy": Actor("value", greedy=True),
    "topBoost": Actor("value", graph=4, greedy=True),
}
BOOST = BASE / "boost.json"


def prepare():
    prior("joint")
    old = json.loads((incoming("joint") / "edges.json").read_text())
    new = json.dumps({"coefficients": [4 * x for x in old["coefficients"]]})
    if BOOST.exists() and BOOST.read_text() != new:
        raise ValueError("graph mismatch")
    BOOST.parent.mkdir(parents=True, exist_ok=True)
    BOOST.write_text(new)


def folder(cfg):
    return incoming("joint") if cfg.arm == "base" else path(cfg.arm)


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
    if cfg.arm == "base":
        prior("joint")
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
                "g61_eval.py",
                "g61_play.py",
                "g61_run.py",
                "g60_pilot.py",
                "g57_uid.py",
                "g16_overlap.py",
                "GRAPH61_PLAN.md",
            )
        },
    }


if __name__ == "__main__":
    prepare()
