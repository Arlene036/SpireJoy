"""All actors evaluated from floor one on identical unseen openings."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import identity
from g54_play import settings as prior
from g54_play import stamp as parent
from g54_runner import BIN
from g55_bank import BASE
from v8_collect import digest


class Actor(NamedTuple):
    parent: str
    model: str = ""
    graph: bool = True

    @property
    def planner(self):
        return self.parent == "team"


ARMS = {
    "win": Actor("win"),
    "strict": Actor("strict"),
    "raw": Actor("raw"),
    "team": Actor("team"),
    "return": Actor("raw", "terminal"),
    "predict": Actor("raw", "predict"),
    "joint": Actor("raw", "joint"),
    "off": Actor("raw", "joint", False),
    "rplan": Actor("team", "terminal"),
    "pplan": Actor("team", "predict"),
    "full": Actor("team", "joint"),
    "poff": Actor("team", "joint", False),
}


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    cmd, e = prior(cfg.parent, h, s, audit=audit)
    if cfg.model:
        folder = BASE / cfg.model
        cmd[2], cmd[-1] = folder / "combat.e2ew", folder / "build.e2ew"
        e["SPIRE_RELATION"] = str(folder / ("edges.json" if cfg.graph else "off.json"))
    return cmd, e


def info(k):
    p = BASE / k
    t = json.loads((p / "training.json").read_text())
    if (
        t["mode"] != k
        or t["weights"] != identity(p)
        or t["tensor"] != digest(p / "scratch.pt")
        or t["aux"] != digest(p / "forecast.pt")
        or t["source"]["train"] != digest(BASE / "train/complete.json")
        or any(digest(Path(k)) != v for k, v in t["source"]["code"].items())
    ):
        raise ValueError("changed fit")
    return t


def stamp(k):
    cfg = ARMS[k]
    cmd, env = settings(k, "Silent", 0)
    if cmd[0] != BIN:
        raise ValueError("wrong runner")
    files = [*cmd[:3], cmd[-1], Path(env["SPIRE_RELATION"])]
    if "SPIRE_NAV53" in env:
        files.append(Path(env["SPIRE_NAV53"]))
    if cfg.model:
        info(cfg.model)
    return {
        "key": k,
        "parent": parent(cfg.parent),
        "config": cfg._asdict(),
        "training": digest(BASE / cfg.model / "training.json") if cfg.model else None,
        "files": {str(p): digest(p) for p in files},
        "code": {
            k: digest(Path(k))
            for k in ("g55_play.py", "g55_eval.py", "g55_bank.py", "GRAPH55_PLAN.md")
        },
    }
