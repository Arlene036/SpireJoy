"""Independent manifests for each factorial arm, with paired inference toggles."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM, identity
from g56_pilot import CONFIGS
from g56_play import info as prefix
from g56_policy import MID, SEED, STEPS, setup
from g57_play import info as previous_info
from g57_policy import path as prev
from g58_policy import ARMS as NEW
from g58_policy import BASE, hashes
from g58_policy import path as current
from v8_collect import digest

TEST = [b + s for b in (157100000, 157300000, 157500000, 157700000) for s in range(250)]


class Actor(NamedTuple):
    arm: str
    plan: str = "guard"
    step: int = STEPS
    graph: bool = True
    temp: float = 1.0
    combat: str | None = None

    @property
    def planner(self):
        return bool(self.plan)


ARMS = {
    "win": Actor("victory"),
    "pre": Actor("strict", step=MID),
    "strict": Actor("strict"),
    "course": Actor("course"),
    "shared": Actor("full"),
    "private": Actor("private"),
    "rank": Actor("rank"),
    "flat": Actor("flat"),
    "full": Actor("combined"),
    "off": Actor("combined", graph=False),
    "swapBuild": Actor("combined", combat="private"),
    "swapCombat": Actor("private", combat="combined"),
    "raw": Actor("combined", ""),
    "barePrivate": Actor("private", ""),
    "bareShared": Actor("full", ""),
    "privateOff": Actor("private", graph=False),
}


def path(arm, step):
    return (current if arm in NEW else prev)(arm, step)


def info(arm):
    if arm not in NEW:
        return previous_info(arm)
    home = BASE / arm
    record = json.loads((home / "training.json").read_text())
    init = 0 if arm == "victory" else MID
    old = prefix("wide")
    if (
        record["arm"] != arm
        or record["seed"] != SEED
        or record["plan"] != "guard"
        or record["prefix"] != (old["tensors"][str(MID)] if init else None)
        or record["source"] != hashes()
        or record["steps"] != STEPS - init
        or record["weights"][str(init)] != old["weights"][str(init)]
        or record["history"] != digest(home / "train.jsonl")
    ):
        raise ValueError("mismatched prefix, rollout or training configuration")
    for i in sorted({init, MID, MID + 32, STEPS}):
        f = path(arm, i)
        if record["weights"][str(i)] != identity(f) or record["tensors"][
            str(i)
        ] != digest(f / "scratch.pt"):
            raise ValueError("weights changed")
    return record


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    c, e = setup(path(cfg.arm, cfg.step), h, s, STREAM, cfg.plan, cfg.graph, audit)
    if cfg.combat:
        c[2] = path(cfg.combat, cfg.step) / "combat.e2ew"
    if cfg.temp != 1.0:
        e["SPIRE_TEMP47"] = str(cfg.temp)
    return c, e


def stamp(k):
    cfg = ARMS[k]
    info(cfg.arm)
    if cfg.combat:
        info(cfg.combat)
    cmd, e = settings(k, "Silent", 0)
    files = [*cmd[:3], cmd[-1], Path(e["SPIRE_RELATION"])]
    return {
        "key": k,
        "source": digest(path(cfg.arm, cfg.step).parent / "training.json"),
        "actor": cfg._asdict(),
        "search": list(CONFIGS[cfg.plan]) if cfg.plan else None,
        "files": {str(f): digest(f) for f in files},
        "code": {
            f: digest(Path(f))
            for f in (
                "g58_eval.py",
                "g58_play.py",
                "g58_run.py",
                "g57_uid.py",
                "g16_overlap.py",
                "GRAPH58_PLAN.md",
            )
        },
    }
