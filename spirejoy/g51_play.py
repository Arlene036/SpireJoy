"""Inference switches for controlled comparisons on disjoint starts."""

import json
import subprocess
from pathlib import Path

from g26_eval import identity
from g48_data import setup
from g48_play import counts
from g49_play import config as base
from g49_play import extra
from g49_play import model as frozen
from g49_play import module_paths as modules
from g49_play import policy as previous
from g51_bank import CFG, ROOT
from g51_infer import BIN
from joyrm.scratch27 import evaluate
from v8_collect import digest

ARMS = {
    "win51": ("win49", None, None, False, None),
    "strict51": ("strict49", None, None, False, None),
    "ref51": ("ref49", None, None, False, None),
    "plan51": ("ref49", None, None, False, 1),
    "mainplan51": ("ref49", None, None, False, 2),
    "limited51": ("ref49", "limited", "limit", True, None),
    "free51": ("ref49", "free", "all", True, None),
    "primary51": ("ref49", "free", "turn", True, None),
    "combat51": ("ref49", "free", "all", False, None),
    "blind51": ("ref49", "free", "all", True, None),
    "heavy51": ("ref49", "free", "all", True, None),
}


def config(name):
    ref, part, direct, draft, probe = ARMS[name]
    cfg = base(ref)
    return dict(
        cfg,
        part=part,
        draft=draft,
        direct=direct,
        probe=list(CFG[:-1]) + [probe] if probe else None,
        off=name == "blind51",
        gain=4.0 if name == "heavy51" else cfg["gain"],
    )


def policy(name):
    return previous(ARMS[name][0])


def module_paths(name):
    return modules(ARMS[name][0])


def options(cfg, draft):
    env = {}
    if cfg["off"]:
        env.update(
            SPIRE_LINK49="0",
            SPIRE_ZERO45="1",
            SPIRE_GAIN47="0",
            SPIRE_RELATION=str(draft / "off.json"),
        )
    if cfg["probe"]:
        env["SPIRE_BLIND51"] = ",".join(map(str, cfg["probe"]))
    if cfg["direct"]:
        env["SPIRE_DIRECT51"] = cfg["direct"]
    return env


def model(key):
    ref = ARMS[key][0]
    m = frozen(ref)
    cfg = config(key)
    if cfg["part"]:
        p = ROOT / cfg["part"]
        t = json.loads((p / "training.json").read_text())
        if (
            t["name"] != cfg["part"]
            or identity(p) != t["weights"]
            or digest(p / "scratch.pt") != t["tensor"]
            or any(digest(Path(k)) != v for k, v in t["files"].items())
            or t["source"]["initial"] != digest(ROOT.parent / "g49/joy/scratch.pt")
            or t["source"]["bank"] != digest(ROOT / "train/complete.json")
        ):
            raise ValueError("inconsistent training")
        m = {**m, "transfer": t["weights"], "tensor": t["tensor"]}
    return {**m, "config": cfg}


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
    env.update(extra(cfg, ROOT))
    env.update(options(cfg, d))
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
    probes = g["probes51"]
    if g["practice"] or g["retry"] or (cfg["probe"] is None and probes):
        raise ValueError("unexpected intervention")
    r = {
        "probes": len(probes),
        "changes": sum(x[-2] != x[-1] for x in probes),
        "hero": hero,
        "opening": s,
        "stream": stream,
        "floor": g["floor"],
        "cap": int("cap" in g),
        "steps": g["end"],
        **evaluate(g),
    }
    return r, g, choices, telemetry, steps
