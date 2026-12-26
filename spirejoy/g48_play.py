"""Run locked combinations without deploying them to the live advisor."""

import json
import subprocess
from collections import Counter
from pathlib import Path

from g46_play import actor
from g47_play import ARMS as PREVIOUS
from g47_play import config as previous_config
from g47_play import model as previous_model
from g47_play import module_paths as inherited
from g48_data import OUT, PARENT, setup
from g48_runner import BIN
from joyrm.scratch27 import evaluate
from v8_collect import digest

# Actor, combat residual, route, gate, conditional graph scale, combat temperature
ARMS = {
    "win48": ("win47", None, False, False, None, 1.0),
    "joy48": ("joy47", None, False, False, None, 1.0),
    "strict48": ("strict47", None, False, False, None, 1.0),
    "parent48": (PARENT, None, False, False, None, 1.0),
    "combat48": (PARENT, "long", False, False, None, 1.0),
    "short48": (PARENT, "short", False, False, None, 1.0),
    "route48": (PARENT, None, True, False, None, 1.0),
    "accept48": (PARENT, None, False, True, None, 1.0),
    "joint48": (PARENT, "long", True, True, None, 1.0),
    "noGate48": (PARENT, "long", True, False, None, 1.0),
    "near48": (PARENT, "short", True, True, None, 1.0),
    "heavy48": (PARENT, "long", True, True, 4.0, 1.0),
    "off48": (PARENT, "long", True, True, 0.0, 1.0),
    "cold48": (PARENT, "long", True, True, None, 0.45),
    "coldRef48": (PARENT, None, False, False, None, 0.45),
}


def policy(name):
    return actor(PREVIOUS[ARMS[name][0]][0])


def module_paths(name):
    base, horizon, route, accept, _, _ = ARMS[name]
    parts = inherited(base)
    if horizon:
        parts["horizon"] = OUT / horizon
    if route:
        parts["build"] = OUT / "build"
    if accept:
        parts["accept"] = OUT / "accept"
    return parts


def config(name):
    base, _, _, _, gain, temp = ARMS[name]
    cfg = previous_config(base)
    if gain is not None:
        cfg["gain"] = gain
    cfg["temperature"] = temp
    return cfg


def model(name):
    base = ARMS[name][0]
    src = previous_model(base)
    if (
        src
        != json.loads(Path("results/graph47.json").read_text())["locks"][base]["model"]
    ):
        raise ValueError("parent changed")
    checks = {}
    for k, p in module_paths(name).items():
        info = json.loads((p / "training.json").read_text())
        if digest(p / "model.json") != info["model"] or any(
            digest(Path(f)) != v for f, v in info["files"].items()
        ):
            raise ValueError("parameters changed")
        checks[k] = info["model"]
    return {"source": src, "parameters": checks, "config": config(name)}


def counts(entries):
    totals = Counter()
    for e in entries:
        if e["route"] == 1:
            if e["potion"]:
                room = e["room"]
                totals[room + "_offer"] += 1
                totals[room + "_spent"] += int(e["class"] in (4, 5))
            if e["mixed"]:
                totals["mixed"] += 1
                totals["shield"] += int(e["block"])
        if e["route"] == 15:
            totals["camp"] += 1
            totals["heal"] += int(e["camp"] == 1574)
            totals["smith"] += int(e["camp"] == 1575)
        if e["route"] == 9:
            totals["map"] += 1
            totals["node" + str(e["map"])] += 1
    return dict(totals)


def collect(name, hero, s, stream, *, save=None):
    cmd, env = setup(hero, s, stream, "trace-cal" if save else "cal", save or "-", BIN)
    b, d, t, c = policy(name)
    cmd[1], cmd[2], cmd[-1] = b / "build.e2ew", t / "combat.e2ew", d / "build.e2ew"
    cfg = config(name)
    env = {
        k: v
        for k, v in env.items()
        if k in ("SPIRE_STATIC45", "SPIRE_STREAM") or not k.startswith("SPIRE_")
    }
    env.update(
        SPIRE_TEMP47=str(cfg["temperature"]),
        SPIRE_RELATION=str(d / "edges.json"),
        SPIRE_COUNTS48="1",
        SPIRE_AUDIT44="1",
        SPIRE_ROUTES47="1",
    )
    if c:
        env["SPIRE_CHOICE44"] = str(c)
    if cfg["mode"]:
        env.update(SPIRE_SPLIT47=cfg["mode"], SPIRE_GAIN47=str(cfg["gain"]))
    for k, p in module_paths(name).items():
        suffix = (
            "45"
            if k in ("turn", "draft")
            else "47"
            if k in ("boss", "gate", "rank")
            else "48"
        )
        env[f"SPIRE_{k.upper()}{suffix}"] = str(p / "model.json")
    run = subprocess.run(cmd, env=env, capture_output=True, timeout=180, check=False)
    if run.returncode:
        raise RuntimeError(run.stderr[-800:])
    g = json.loads(run.stdout)
    audit = list(map(json.loads, run.stderr.splitlines()))
    choices = [x for x in audit if isinstance(x, list) and len(x) != 4]
    steps = [x for x in audit if isinstance(x, list) and len(x) == 4]
    telemetry = counts([x for x in audit if isinstance(x, dict)])
    if [x[0] for x in steps] != list(range(g["end"])):
        raise ValueError("missing steps")
    r = {
        "hero": hero,
        "opening": s,
        "stream": stream,
        "floor": g["floor"],
        "cap": int("cap" in g),
        "steps": g["end"],
        **evaluate(g),
    }
    return r, g, choices, telemetry, steps
