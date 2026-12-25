"""Generate fresh self-play. Evaluation uses the same sampler or a greedy action."""

import json
import os
import subprocess
from pathlib import Path

from g26_build import BIN
from joyrm.scratch26 import ScratchJoy
from v9_data import decode

OUT = Path("runs/g26")
HEROES = ("Ironclad", "Silent")


def play(policy, hero, seed, stream, mode, bin_path=None, graph=True):
    if mode not in ("sample", "greedy", "train"):
        raise ValueError(mode)
    env = dict(
        os.environ,
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(policy / ("edges.json" if graph else "off.json")),
    )
    blob = subprocess.check_output(
        [
            BIN,
            policy / "build.e2ew",
            policy / "combat.e2ew",
            hero,
            str(seed),
            {"train": "trace-cal", "sample": "cal", "greedy": "trace-eval"}[mode],
            bin_path or "-",
        ],
        env=env,
        timeout=120,
    )
    g = json.loads(blob)
    s = ScratchJoy().evaluate(g["bosses"].values())
    record = dict(
        hero=hero,
        seed=seed,
        stream=stream,
        won=int(g["won"]),
        floor=g["floor"],
        cap=int("cap" in g),
        picks=g["picks"],
        size=len(g["deck"]),
        steps=g["end"],
        **s,
    )
    if mode != "train":
        return record, g
    rows = list(decode(bin_path))
    bin_path.unlink()
    edges = {r[0]: r[4] for r in g["kg"]}
    dense = []
    for r in rows:
        if r["dtype"] == 10:
            r["edge"] = edges[r["index"]]
        if r["n_classes"] > 1 and (r["sample"] or "edge" in r):
            dense.append(r)
    return record, dense
