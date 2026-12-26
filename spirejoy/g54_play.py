"""Floor-one actors. No training restarts, retries, or prefix schedules."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import identity
from g53_play import settings as parent
from g53_play import stamp as original
from g54_prefix import BASE
from g54_runner import BIN
from v8_collect import digest


class Actor(NamedTuple):
    parent: str
    model: str = ""
    planner: int = 0
    graph: bool = True


ARMS = {
    "win": Actor("win"),
    "strict": Actor("strict"),
    "raw": Actor("team"),
    "team": Actor("team", "", 1),
    "dual": Actor("team", "", 2),
    "single": Actor("team", "short"),
    "future": Actor("team", "long"),
    "joint": Actor("team", "mixed"),
    "off": Actor("team", "mixed", 0, False),
    "guided": Actor("team", "long", 2),
    "full": Actor("team", "mixed", 2),
}


def settings(k, h, s, audit=True):
    a = ARMS[k]
    cmd, env = parent(a.parent, h, s, audit=audit)
    cmd[0] = BIN
    if not a.planner:
        env.pop("SPIRE_BLIND51", None)
    env["SPIRE_EXTRA54"] = "50" if a.planner == 2 else "0"
    if a.model:
        p = BASE / a.model
        cmd[2] = p / "combat.e2ew"
        cmd[-1] = p / "build.e2ew"
        env["SPIRE_RELATION"] = str(p / ("edges.json" if a.graph else "off.json"))
    return cmd, env


def stamp(key):
    a = ARMS[key]
    c, e = settings(key, "Ironclad", 0)
    names = [c[0], c[1], c[2], c[-1], Path(e["SPIRE_RELATION"])]
    if "SPIRE_NAV53" in e:
        names.append(Path(e["SPIRE_NAV53"]))
    model = None
    if a.model:
        d = BASE / a.model
        t = json.loads((d / "training.json").read_text())
        if (
            t["mode"] != a.model
            or t["weights"] != identity(d)
            or t["tensor"] != digest(d / "scratch.pt")
            or any(digest(Path(k)) != v for k, v in t["source"]["code"].items())
        ):
            raise ValueError("modified branch")
        model = digest(d / "training.json")
    return {
        "key": key,
        "config": a._asdict(),
        "parent": original(a.parent),
        "training": model,
        "files": {str(p): digest(p) for p in names},
        "code": {
            k: digest(Path(k))
            for k in (
                "g54_play.py",
                "g54_eval.py",
                "g54_prefix.py",
                "g54_runner.py",
                "GRAPH54_PLAN.md",
                "joyrm/settled30.py",
            )
        },
    }
