"""Independent PPO checkpoints and matched search interventions."""

import json
from pathlib import Path
from typing import NamedTuple

from g26_eval import STREAM, identity
from g55_play import settings as parent
from g55_play import stamp as previous
from g56_pilot import BASE, CONFIGS, config
from g56_policy import ARMS as PLAN
from g56_policy import BIN, MID, SEED, STEPS, hashes, path, setup
from v8_collect import digest


class Actor(NamedTuple):
    arm: str
    plan: str = ""
    step: int = STEPS
    graph: bool = True

    @property
    def planner(self):
        return bool(self.plan)


ARMS = {
    "win": Actor("victory", "both"),
    "pre": Actor("deep", "both", MID),
    "full": Actor("deep", "both"),
    "off": Actor("deep", "both", graph=False),
    "raw": Actor("deep"),
    "cold": Actor("victory"),
    "wide": Actor("wide", "guard"),
    "toWide": Actor("deep", "guard"),
    "toDeep": Actor("wide", "both"),
    "bareWide": Actor("wide"),
    "noCancel": Actor("deep", "dual"),
    **{k: Actor("rplan", k) for k in ("base", "guard", "dual", "both")},
}


def info(arm):
    home = BASE / arm
    record = json.loads((home / "training.json").read_text())
    if (
        record["arm"] != arm
        or record["plan"] != PLAN[arm]
        or record["seed"] != SEED
        or record["source"] != hashes()
        or record["steps"] != STEPS
        or record["history"] != digest(home / "train.jsonl")
    ):
        raise ValueError("wrong training manifest")
    for i in (0, MID, STEPS):
        p = path(arm, i)
        if record["weights"][str(i)] != identity(p) or record["tensors"][
            str(i)
        ] != digest(p / "scratch.pt"):
            raise ValueError("model changed")
    return record


def settings(k, h, s, audit=True):
    cfg = ARMS[k]
    if cfg.arm == "rplan":
        cmd, e = config(*parent("rplan", h, s, audit), cfg.plan)
        cmd[0] = BIN
        return cmd, e
    return setup(path(cfg.arm, cfg.step), h, s, STREAM, cfg.plan, cfg.graph, audit)


def stamp(k):
    cfg = ARMS[k]
    if cfg.arm == "rplan":
        source = previous("rplan")
    else:
        info(cfg.arm)
        source = digest(BASE / cfg.arm / "training.json")
    cmd, e = settings(k, "Silent", 0)
    files = [*cmd[:3], cmd[-1], Path(e["SPIRE_RELATION"])]
    if "SPIRE_NAV53" in e:
        files.append(Path(e["SPIRE_NAV53"]))
    return {
        "key": k,
        "source": source,
        "actor": cfg._asdict(),
        "search": list(CONFIGS[cfg.plan]) if cfg.plan else None,
        "files": {str(f): digest(f) for f in files},
        "code": {
            f: digest(Path(f))
            for f in ("g56_eval.py", "g56_play.py", "GRAPH56_PLAN.md")
        },
    }
