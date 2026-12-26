"""Independent manifests for each factorial arm, with paired inference toggles."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM, identity
from g56_pilot import CONFIGS
from g56_play import info as prefix
from g56_policy import MID, SEED, STEPS, setup
from g57_policy import BASE, hashes, path
from v8_collect import digest

TEST = [b + s for b in (155100000, 155300000, 155500000, 155700000) for s in range(250)]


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
    "distill": Actor("distill"),
    "full": Actor("full"),
    "off": Actor("full", graph=False),
    "swapBuild": Actor("full", combat="course"),
    "swapCombat": Actor("course", combat="full"),
    "early": Actor("full", step=MID + 32),
    "raw": Actor("full", ""),
    "cool": Actor("full", "", temp=0.30),
    "bareStrict": Actor("strict", ""),
    "bareCourse": Actor("course", ""),
    "bareDistill": Actor("distill", ""),
    "barePre": Actor("strict", "", step=MID),
    "bareWin": Actor("victory", ""),
}


def info(arm):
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
        "source": digest(BASE / cfg.arm / "training.json"),
        "actor": cfg._asdict(),
        "search": list(CONFIGS[cfg.plan]) if cfg.plan else None,
        "files": {str(f): digest(f) for f in files},
        "code": {
            f: digest(Path(f))
            for f in ("g57_eval.py", "g57_play.py", "GRAPH57_PLAN.md")
        },
    }
