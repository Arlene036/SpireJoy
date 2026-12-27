"""Frozen actor controls with explicit inference temperatures."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM
from g60_pilot import TEMP
from g64_pilot import setup
from g64_policy import BASE, REGIMES, info, path
from v8_collect import digest


class Actor(NamedTuple):
    arm: str
    mode: str = "unit"
    graph: int = 1
    greedy: bool = False
    horizon: str = "one"

    @property
    def planner(self):
        return True


ARMS = {
    "base": Actor("base"),
    **{k: Actor(k, mode=t[1], horizon=t[0]) for k, t in REGIMES.items()},
    "cold": Actor("full", horizon="both"),
    "warm": Actor("unit", mode="draft", horizon="both"),
    "off": Actor("full", mode="draft", graph=0, horizon="both"),
    "boost": Actor("full", mode="draft", graph=4, horizon="both"),
}


def configured(folder, h, s, stream, horizon, mode, graph=True, audit=False):
    c, e = setup(folder, h, s, stream, horizon, graph, audit)
    e["SPIRE_FAMILIES60"] = ",".join(map(str, TEMP[mode]))
    return c, e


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
    c, e = configured(
        folder(cfg), h, s, STREAM, cfg.horizon, cfg.mode, cfg.graph, audit
    )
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
                "g64_eval.py",
                "g64_play.py",
                "g64_run.py",
                "g60_pilot.py",
                "g64_pilot.py",
                "g57_uid.py",
                "g16_overlap.py",
                "GRAPH64_PLAN.md",
            )
        },
    }


if __name__ == "__main__":
    prepare()
