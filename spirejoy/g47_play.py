"""Immutable scratch actors with independently switchable ranking, take and boss modules."""

import json
import os
import subprocess
from hashlib import sha256
from pathlib import Path

from g26_eval import encode
from g46_play import HEADS, OLD, actor
from g46_play import model as reference
from g47_data import OUT
from g47_runner import BIN
from joyrm.scratch27 import evaluate
from v8_collect import digest

# (reference, draft path, explicit conditional gain, boss adjustment, combat temperature)
ARMS = {
    "win47": ("win46", None, None, None, 1.0),
    "joy47": ("joy46", None, None, None, 1.0),
    "strict47": ("strict46", None, None, None, 1.0),
    "parent47": ("paired46", None, None, None, 1.0),
    "rank47": ("paired46", "rank", None, None, 1.0),
    "gate47": ("paired46", "gate", None, None, 1.0),
    "draft47": ("paired46", "split", None, None, 1.0),
    "boss47": ("paired46", None, None, "boss", 1.0),
    "joint47": ("paired46", "split", None, "boss", 1.0),
    "off47": ("paired46", "split", 0.0, "boss", 1.0),
    "unit47": ("paired46", "split", 1.0, "boss", 1.0),
    "heavy47": ("paired46", "split", 4.0, "boss", 1.0),
    "clear47": ("paired46", "split", None, "clear", 1.0),
    "cool47": ("paired46", "split", None, "boss", 0.45),
    "coolBase47": ("paired46", None, None, None, 0.45),
}


def module_paths(key):
    base, split, _, boss, _ = ARMS[key]
    modules = {}
    if base == "paired46":
        modules.update(turn=HEADS["tactical"], draft=HEADS["swap"])
    if split:
        modules.update(rank=OUT / "rank", gate=OUT / "gate")
    if boss:
        modules["boss"] = OUT / boss
    return modules


def config(key):
    _, split, gain, _, temperature = ARMS[key]
    if gain is None and split:
        gain = json.loads((OUT / "rank/model.json").read_text())["gain"]
    return {"mode": split, "gain": gain, "temperature": temperature}


def model(key):
    base = ARMS[key][0]
    prev = reference(base)
    if (
        prev
        != json.loads(Path("results/graph46.json").read_text())["locks"][base]["model"]
    ):
        raise ValueError("changed starting policy")
    modules = {}
    for name, folder in module_paths(key).items():
        m = json.loads((folder / "training.json").read_text())
        if digest(folder / "model.json") != m["model"] or any(
            digest(Path(k)) != v for k, v in m["files"].items()
        ):
            raise ValueError("invalid module")
        modules[name] = m["model"]
    return {"source": prev, "parameters": modules, "config": config(key)}


def collect(key, hero, s, stream, *, save=None):
    b, d, t, c = actor(ARMS[key][0])
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(stream),
        SPIRE_AUDIT44="1",
        SPIRE_ROUTES47="1",
        SPIRE_RELATION=str(d / "edges.json"),
        SPIRE_STATIC45=str(OLD / "content.json"),
        VECLIB_MAXIMUM_THREADS="1",
    )
    cfg = config(key)
    if c:
        env["SPIRE_CHOICE44"] = str(c)
    if cfg["mode"]:
        env.update(SPIRE_SPLIT47=cfg["mode"], SPIRE_GAIN47=str(cfg["gain"]))
    for name, p in module_paths(key).items():
        env["SPIRE_" + name.upper() + ("45" if name in ("turn", "draft") else "47")] = (
            str(p / "model.json")
        )
    env["SPIRE_TEMP47"] = str(cfg["temperature"])
    out = subprocess.run(
        [
            BIN,
            b / "build.e2ew",
            t / "combat.e2ew",
            hero,
            str(s),
            "trace-cal" if save else "cal",
            save or "-",
            "--draft",
            d / "build.e2ew",
        ],
        check=False,
        env=env,
        capture_output=True,
        timeout=180,
    )
    if out.returncode:
        raise RuntimeError(out.stderr[-720:])
    g = json.loads(out.stdout)
    audit = list(map(json.loads, out.stderr.splitlines()))
    choices = [v for v in audit if len(v) != 4]
    steps = [v for v in audit if len(v) == 4]
    if [v[0] for v in steps] != list(range(g["end"])):
        raise ValueError("missing decisions")
    n = next((i for i, k, is_boss, _ in steps if is_boss and k == 1), len(steps))
    prefix = sha256(encode(steps[:n]).encode()).hexdigest()
    r = {
        "hero": hero,
        "opening": s,
        "stream": stream,
        "floor": g["floor"],
        "cap": int("cap" in g),
        "steps": g["end"],
        **evaluate(g),
    }
    return r, g, choices, prefix, steps
