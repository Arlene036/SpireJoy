"""Register the supplemental no-graph arm without changing the locked experiment."""

import json
import sys
from pathlib import Path

import g56_eval as study
from g56_play import ARMS, PLAN, Actor, info
from g56_policy import BASE, MID, STEPS, path
from v8_collect import digest


def register():
    PLAN["blind"] = "both"
    ARMS["blind"] = Actor("blind", "both", graph=False)


def initial(meta):
    for part in ("build", "combat"):
        if len({m["weights"]["0"][part] for m in meta.values()}) != 1:
            raise ValueError("initial neural weights differ")
    for k, m in meta.items():
        ref = m["weights"]["0"]["edges"]
        if k != "blind" and ref != meta["deep"]["weights"]["0"]["edges"]:
            raise ValueError("mismatched prior")
        if any(v["edges"] != ref for v in m["weights"].values()):
            raise ValueError("prior changed across training")


def verify():
    register()
    root = BASE / "blind"
    record = json.loads((root / "ablation.json").read_text())
    if record != {
        "code": digest(Path("g56_graph.py")),
        "history": digest(root / "training.json"),
        "prior": digest(path("blind", 0) / "edges.json"),
    }:
        raise ValueError("changed ablation inputs")
    for i in (0, MID, STEPS):
        folder = path("blind", i)
        for filename in ("edges.json", "off.json"):
            if json.loads((folder / filename).read_text()) != {
                "coefficients": [0] * 10
            }:
                raise ValueError("graph leak")
    initial({k: info(k) for k in PLAN})
    return record


if __name__ == "__mp_main__":
    register()

if __name__ == "__main__":
    verify()
    study.play("blind", int(sys.argv[1]))
