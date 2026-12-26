"""Use the same CPU runner, sampling stream and temperature for all held-out arms."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import encode, identity
from g51_clean import policy
from g52_more import header
from g52_play import BASE as OLD
from g52_play import lock
from g53_runner import BIN
from g53_screen import BASE, command
from v8_collect import digest


class Actor(NamedTuple):
    tower: str
    route: str = "base"
    planner: bool = False
    graph: int = 1
    auxiliary: bool = False


ARMS = {
    "win": Actor("victory51"),
    "pre": Actor("pre51"),
    "strict": Actor("two51"),
    "parent": Actor("tuned"),
    "terminal": Actor("tuned", "terminal"),
    "progress": Actor("tuned", "progress"),
    "edge": Actor("edge", "progress"),
    "off": Actor("edge", "progress", graph=0),
    "gain": Actor("edge", "progress", graph=4),
    "plain": Actor("plain", "progress"),
    "search": Actor("tuned", "base", True),
    "map": Actor("tuned", "old", True),
    "all": Actor("tuned", "base", True, auxiliary=True),
    "learned": Actor("tuned", "progress", True),
    "pilot": Actor("edge", "progress", True),
    "team": Actor("edge", "progress", True, auxiliary=True),
}


def boost():
    spec = json.loads((BASE / "edge/edges.json").read_text())
    if any(spec["coefficients"]):
        raise ValueError("unexpected direct path")
    spec["context39"] = [[4 * x for x in row] for row in spec["context39"]]
    return encode(spec)


def settings(key, h, s, audit=True):
    cfg = ARMS[key]
    if cfg.tower.endswith("51"):
        return command(h, s, name=cfg.tower, audit=audit)
    cmd, env = command(h, s, name="search52" if cfg.planner else "split52", audit=audit)
    p = (OLD if cfg.tower == "tuned" else BASE) / cfg.tower
    cmd[2] = p / "combat.e2ew"
    cmd[-1] = p / "build.e2ew"
    env["SPIRE_RELATION"] = str(
        BASE / "boost.json"
        if cfg.graph == 4
        else p / ("edges.json" if cfg.graph else "off.json")
    )
    if cfg.auxiliary:
        cmd[1] = policy("ref51")[0] / "build.e2ew"
    if cfg.route != "base":
        other = policy("ref51")[0] if cfg.route == "old" else BASE / cfg.route
        env.update(SPIRE_KIND53="9", SPIRE_NAV53=str(other / "build.e2ew"))
    return cmd, env


def validated(key):
    p = BASE / key
    rec = json.loads((p / "training.json").read_text())
    if rec["weights"] != identity(p) or rec["tensor"] != digest(p / "scratch.pt"):
        raise ValueError("changed model")
    if key in ("edge", "plain"):
        src = rec["source"]
        if (
            len(rec["history"]) != 64
            or src["runner"] != digest(BIN)
            or src["map"] != identity(BASE / "progress")
            or any(digest(Path(f)) != v for f, v in src["code"].items())
        ):
            raise ValueError("joint training")
    elif rec["code"] != digest(Path("g53_nav.py")) or rec["data"] != digest(
        BASE / "train/complete.json"
    ):
        raise ValueError("navigation training")
    return digest(p / "training.json")


def stamp(key):
    cfg = ARMS[key]
    cmd, env = settings(key, "Silent", 0)
    if cfg.graph == 4 and (BASE / "boost.json").read_text() != boost():
        raise ValueError("invalid graph boost")
    names = [cmd[0], cmd[1], cmd[2], cmd[-1], Path(env["SPIRE_RELATION"])]
    if "SPIRE_NAV53" in env:
        names.append(Path(env["SPIRE_NAV53"]))
    if cfg.tower.endswith("51"):
        lock(cfg.tower)
    if cfg.auxiliary or cfg.route == "old":
        header("route52")
    if cfg.tower == "tuned":
        header("tuned52")
    return {
        "config": cfg._asdict(),
        "key": key,
        "training": {
            p: validated(p)
            for p in (cfg.route, cfg.tower)
            if p in ("terminal", "progress", "edge", "plain")
        },
        "files": {str(f): digest(f) for f in names},
        "code": {
            f: digest(Path(f))
            for f in (
                "g53_runner.py",
                "g53_screen.py",
                "g53_play.py",
                "g53_eval.py",
                "GRAPH53_PLAN.md",
                "joyrm/settled30.py",
                "g34_eval.py",
            )
        },
    }
