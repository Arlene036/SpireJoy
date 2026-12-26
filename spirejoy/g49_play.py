"""Hold the scratch self-play policy constant across matched interventions."""

import json
import subprocess
from pathlib import Path

from g26_eval import identity
from g48_data import setup
from g48_play import config as inherited
from g48_play import counts
from g48_play import model as frozen
from g48_play import module_paths as paths
from g48_play import policy as previous
from g49_bank import BASE, SOURCE
from g49_runner import BIN
from joyrm.scratch27 import evaluate
from v8_collect import digest

# Checkpoint, combat window, draft enabled, internal graph multiplier, score scale
ARMS = {
    "win49": (None, "none", False, 1.0, 1.0),
    "strict49": (None, "none", False, 1.0, 1.0),
    "ref49": (None, "none", False, 1.0, 1.0),
    "joy49": ("joy", "fromboss", True, 1.0, 1.0),
    "two49": ("strict", "fromboss", True, 1.0, 1.0),
    "joint49": ("joint", "fromboss", True, 1.0, 1.0),
    "early49": ("early", "fromboss", True, 1.0, 1.0),
    "draft49": ("joint", "none", True, 1.0, 1.0),
    "once49": ("joint", "once", False, 1.0, 1.0),
    "boss49": ("joint", "boss", False, 1.0, 1.0),
    "turn49": ("joint", "fromboss", False, 1.0, 1.0),
    "all49": ("joint", "always", False, 1.0, 1.0),
    "blind49": ("joint", "fromboss", True, 0.0, 1.0),
    "loud49": ("joint", "fromboss", True, 4.0, 1.0),
    "strong49": ("joint", "fromboss", True, 1.0, 2.0),
}


def source(key):
    return {"win49": "win48", "strict49": "strict48"}.get(key, SOURCE)


def config(key):
    part, window, draft, scale, amplitude = ARMS[key]
    return {
        **inherited(source(key)),
        "temperature": 0.45,
        "part": part,
        "window": window,
        "draft": draft,
        "scale": scale,
        "amplitude": amplitude,
    }


def policy(key):
    return previous(source(key))


def module_paths(key):
    return paths(source(key))


def model(key):
    old = source(key)
    m = frozen(old)
    if m != json.loads(Path("results/graph48.json").read_text())["locks"][old]["model"]:
        raise ValueError("reference changed")
    part = ARMS[key][0]
    hashes = None
    if part:
        p = BASE / part
        record = json.loads((p / "training.json").read_text())
        hashes = identity(p)
        if (
            record["name"] != part
            or hashes != record["weights"]
            or digest(p / "scratch.pt") != record["tensor"]
            or any(digest(Path(f)) != v for f, v in record["files"].items())
            or record["source"]["manifest"] != digest(BASE / "train/complete.json")
        ):
            raise ValueError("model changed")
    return {
        "source": m,
        "transfer": hashes,
        "parameters": m["parameters"],
        "config": config(key),
    }


def extra(cfg, folder):
    if not cfg["part"]:
        return {}
    return {
        "SPIRE_PAIR49": str(folder / cfg["part"]),
        "SPIRE_WINDOW49": cfg["window"],
        "SPIRE_DRAFT49": str(int(cfg["draft"])),
        "SPIRE_LINK49": str(cfg["scale"]),
        "SPIRE_AMPLITUDE49": str(cfg["amplitude"]),
    }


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
    env.update(extra(cfg, BASE))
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
