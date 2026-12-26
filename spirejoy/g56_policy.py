"""Actor configuration and fixed, public, combat-only logit offsets for scratch runs."""

import os
from pathlib import Path

import numpy as np

from g56_mix import BIN
from g56_pilot import BASE, config
from v8_collect import digest

START = 152100000
SEED = 561216
STEPS = 128
MID = 64
ARMS = {"victory": "both", "wide": "guard", "deep": "both"}


def hashes():
    return {
        "binary": digest(BIN),
        "code": {
            s: digest(Path(s))
            for s in (
                "g56_train.py",
                "g56_policy.py",
                "g56_pilot.py",
                "g56_mix.py",
                "g56_runner.py",
                "g26_model.py",
                "g27_train.py",
                "g31_fresh.py",
                "g27_graph.py",
                "joyrm/settled30.py",
                "joyrm/scratch27.py",
                "GRAPH56_PLAN.md",
            )
        },
    }


def path(arm, step):
    return BASE / arm / f"step{step}"


def offset(scores):
    x = np.asarray(scores, dtype=np.int32)
    if x.ndim != 2 or x.shape[0] != 3 or x.shape[1] < 2:
        raise ValueError("bad probe")
    q = x.sum(0, dtype=np.int32)
    return np.maximum((q - q.max()).astype(np.float32) / np.float32(len(x) * 12), -9.0)


def setup(folder, h, s, stream, plan, graph=True, audit=False):
    c = [
        BIN,
        folder / "build.e2ew",
        folder / "combat.e2ew",
        h,
        str(s),
        "cal",
        "-",
        "--draft",
        folder / "build.e2ew",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM=str(stream),
        SPIRE_RELATION=str(folder / ("edges.json" if graph else "off.json")),
    )
    if plan:
        config(c, env, plan)
        c[0] = BIN
        env["SPIRE_BLIND51"] = env["SPIRE_BLIND51"].rsplit(",", 1)[0] + ",4"
    if audit:
        env.update(SPIRE_COUNTS48="1", SPIRE_AUDIT44="1", SPIRE_ROUTES47="1")
    return c, env
