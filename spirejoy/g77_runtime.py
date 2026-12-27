"""Evaluation-only temperatures, applied after the fixed unit-temperature training setup."""

from pathlib import Path

import g77_play
from g60_pilot import TEMP
from v8_collect import digest

PARENT = {"cold": "full", "sharpen": "strict"}


def settings(k, h, s, audit=True):
    cmd, env = g77_play.settings(PARENT.get(k, k), h, s, audit)
    if k in PARENT:
        cfg = g77_play.ARMS[k]
        if cfg._replace(mode="unit") != g77_play.ARMS[PARENT[k]]:
            raise ValueError("unexpected temperature contrast")
        env["SPIRE_FAMILIES60"] = ",".join(map(str, TEMP[cfg.mode]))
    return cmd, env


def stamp(k):
    record = g77_play.stamp(PARENT.get(k, k))
    record.update(key=k, actor=g77_play.ARMS[k]._asdict())
    _, env = settings(k, "Silent", 0)
    record["sampler"] = {key: v for key, v in env.items() if key.startswith("SPIRE_")}
    record["code"]["g77_runtime.py"] = digest(Path(__file__))
    return record
