"""Actor wiring. Separate draft checkpoints are never loaded for other menus."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM, identity
from g56_policy import setup
from g57_policy import path as prev
from g59_pilot import SEARCH, apply
from g59_policy import BASE, FIRST, info, path, prior
from v8_collect import digest


class Actor(NamedTuple):
    arm: str
    plan: str = "guard"
    draft: str = ""
    graph: bool = True

    @property
    def planner(self):
        return True


ARMS = {
    "win": Actor("victory"),
    "topWin": Actor("victory", "greedy"),
    "strict": Actor("strict"),
    "base": Actor("base"),
    "topBase": Actor("base", "greedy"),
    "single": Actor("base", draft="single"),
    "early": Actor("base", draft="early"),
    "full": Actor("base", draft="paired"),
    "off": Actor("base", draft="paired", graph=False),
    "delay": Actor("base", "delay", "paired"),
    "topFull": Actor("base", "greedy", "paired"),
    "course": Actor("course"),
    "greedy": Actor("course", "greedy"),
    "sustain": Actor("sustain"),
    "topSustain": Actor("sustain", "greedy"),
}


def folder(cfg):
    return prev("course", FIRST) if cfg.arm == "base" else path(cfg.arm)


def adapter(d):
    home = BASE / d
    m = json.loads((home / "training.json").read_text())
    parent = prev("course", FIRST)
    if (
        m["arm"] != d
        or m["weights"] != identity(home)
        or m["prefix"] != digest(parent / "scratch.pt")
        or m["source"] != digest(Path("g59_fit.py"))
        or m["tensors"] != digest(home / "scratch.pt")
        or m["panel"] != digest(BASE / "train/complete.json")
        or m["weights"]["edges"] != identity(parent)["edges"]
        or not all(x.startswith("base.head_ooc.") for x in m["changed"])
    ):
        raise ValueError("changed fit")
    return m


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    c, e = setup(folder(cfg), h, s, STREAM, "guard", cfg.graph, audit)
    if apply(e, cfg.plan):
        c[5] = "eval"
    if cfg.draft:
        c[-1] = BASE / cfg.draft / "build.e2ew"
    return c, e


def stamp(k):
    cfg = ARMS[k]
    if cfg.arm == "base":
        prior("course")
    else:
        info(cfg.arm)
    if cfg.draft:
        adapter(cfg.draft)
    cmd, e = settings(k, "Silent", 0)
    if cfg.draft and cmd[:3] != settings("base", "Silent", 0)[0][:3]:
        raise ValueError("draft leaked into other decisions")
    files = [*cmd[:3], cmd[-1], Path(e["SPIRE_RELATION"])]
    return {
        "key": k,
        "source": digest(folder(cfg).parent / "training.json"),
        "actor": cfg._asdict(),
        "search": list(SEARCH[cfg.plan]),
        "files": {str(f): digest(f) for f in files},
        "code": {
            f: digest(Path(f))
            for f in (
                "g59_eval.py",
                "g59_play.py",
                "g59_run.py",
                "g59_pilot.py",
                "g57_uid.py",
                "g16_overlap.py",
                "GRAPH59_PLAN.md",
            )
        },
    }
