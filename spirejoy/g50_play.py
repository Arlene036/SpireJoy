"""Inference-only configurations. No proposal or replay privileges."""

import json
import subprocess
from pathlib import Path

from g26_eval import identity
from g48_play import counts
from g49_bank import actor
from g49_play import BIN, extra
from g49_play import collect as frozen
from g49_play import model as previous
from g49_play import module_paths as heads
from g49_play import policy as old
from g50_bank import BASE
from joyrm.scratch27 import evaluate
from v8_collect import digest

ORIGINAL = {"win50": "win49", "strict50": "strict49", "ref50": "ref49"}
ARMS = {
    "win50": None,
    "strict50": None,
    "ref50": None,
    "reach50": ("reach", True, 1.0, 1.0),
    "local50": ("local", True, 1.0, 1.0),
    "sequence50": ("sequence", True, 1.0, 1.0),
    "control50": ("control", True, 1.0, 1.0),
    "turn50": ("sequence", False, 1.0, 1.0),
    "scale50": ("sequence", True, 1.0, 4.0),
    "blind50": ("sequence", True, 0.0, 1.0),
    "heavy50": ("sequence", True, 16.0, 1.0),
    "boost50": ("reach", True, 1.0, 4.0),
}


def source(key):
    if key not in ARMS:
        raise KeyError(key)
    return ORIGINAL.get(key, "ref49")


def policy(key):
    return old(source(key))


def module_paths(key):
    return heads(source(key))


def config(key):
    from g49_play import config as base

    cfg = base(source(key))
    if ARMS[key] is None:
        return cfg
    part, draft, scale, amp = ARMS[key]
    return dict(
        cfg, part=part, draft=draft, window="always", scale=scale, amplitude=amp
    )


def model(key):
    cfg = config(key)
    m = previous(source(key))
    if cfg["part"] is None:
        return m
    p = BASE / cfg["part"]
    t = json.loads((p / "training.json").read_text())
    if (
        t["name"] != cfg["part"]
        or identity(p) != t["weights"]
        or digest(p / "scratch.pt") != t["tensor"]
        or any(digest(Path(f)) != v for f, v in t["files"].items())
        or t["source"]["initial"] != digest(BASE.parent / "g49/joy/scratch.pt")
        or t["source"]["manifest"] != digest(BASE / "fork/complete.json")
    ):
        raise ValueError("changed residual")
    return {**m, "config": cfg, "transfer": t["weights"], "tensors": t["tensor"]}


def collect(key, h, s, stream, *, save=None):
    if ARMS[key] is None:
        return frozen(source(key), h, s, stream, save=save)
    cmd, env = actor(h, s, "trace-cal" if save else "cal", save or "-", BIN)
    env.update(
        SPIRE_STREAM=str(stream),
        SPIRE_COUNTS48="1",
        SPIRE_AUDIT44="1",
        SPIRE_ROUTES47="1",
    )
    env.update(extra(config(key), BASE))
    if any(
        k in env
        for k in ("SPIRE_PATH50", "SPIRE_PROPOSE50", "SPIRE_RETRY34", "SPIRE_REHEARSE")
    ):
        raise ValueError("training access")
    p = subprocess.run(cmd, env=env, capture_output=True, timeout=180, check=True)
    g = json.loads(p.stdout)
    audit = list(map(json.loads, p.stderr.splitlines()))
    steps = [x for x in audit if isinstance(x, list) and len(x) == 4]
    actions = [x for x in audit if isinstance(x, list) and len(x) != 4]
    telemetry = counts([x for x in audit if isinstance(x, dict)])
    if (
        [x[0] for x in steps] != list(range(g["end"]))
        or g["retry"]
        or g["practice"]
        or "probes50" in g
    ):
        raise ValueError("incomplete or assisted evaluation")
    row = {
        "hero": h,
        "opening": s,
        "stream": stream,
        "floor": g["floor"],
        "cap": int("cap" in g),
        "steps": g["end"],
        **evaluate(g),
    }
    return row, g, actions, telemetry, steps
