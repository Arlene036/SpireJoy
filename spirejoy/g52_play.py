"""Inference for Scratch 52. No external policy, data or game client needed."""

import json
import os
import subprocess
from pathlib import Path

from g26_eval import STREAM, identity
from g48_play import counts
from g51_bank import CFG
from g51_clean import CHECKPOINT, model, policy
from g52_infer import BIN
from joyrm.scratch27 import evaluate
from v8_collect import digest

BASE = Path("runs/g52")
TEST = [s + i for s in (144300000, 144500000, 144700000, 144900000) for i in range(250)]
# combat, draft, graph, online combat budget
ARMS = {
    **{k: (k, k, True, None) for k in CHECKPOINT},
    "combat52": ("combat", "pre51", True, None),
    "flat52": ("flat", "flat", True, None),
    "split52": ("split", "split", True, None),
    "off52": ("split", "split", False, None),
    "fixed52": ("combat", "split", True, None),
    "fixedflat52": ("combat", "flat", True, None),
    "search52": ("split", "split", True, CFG),
    "probe52": ("combat", "pre51", True, CFG),
    "flatplan52": ("flat", "flat", True, CFG),
}


def paths(key):
    c, d, _, _ = ARMS[key]
    b = key if key in CHECKPOINT else "pre51"
    return tuple(policy(x)[0] if x in CHECKPOINT else BASE / x for x in (b, c, d))


def check(p):
    t = json.loads((p / "training.json").read_text())
    if (
        t["key"] != p.name
        or identity(p) != t["weights"]
        or digest(p / "scratch.pt") != t["tensor"]
        or any(digest(Path(f)) != v for f, v in t["files"].items())
        or t["source"]["pre"] != model("pre51")["tensor"]
    ):
        raise ValueError("student identity")
    return t["weights"]


def lock(key):
    return {
        "actor": key,
        "config": json.loads(json.dumps(ARMS[key])),
        "runner": digest(BIN),
        "base": model(key if key in CHECKPOINT else "pre51")["weights"],
        "train": {p.name: check(p) for p in set(paths(key)) if p.parent == BASE},
        "code": {
            f: digest(Path(f))
            for f in (
                "g52_infer.py",
                "g52_play.py",
                "g52_eval.py",
                "g51_clean.py",
                "g51_infer.py",
                "g51_runner.py",
                "g51_eval.py",
                "joyrm/settled30.py",
                "GRAPH52_PLAN.md",
            )
        },
    }


def setup(key, h, s, mode="cal", dst="-", stream=STREAM, *, audit=True):
    b, c, d = paths(key)
    _, head, kg, cfg = ARMS[key]
    cmd = [
        BIN,
        b / "build.e2ew",
        c / "combat.e2ew",
        h,
        str(s),
        mode,
        dst,
        "--draft",
        d / "build.e2ew",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        SPIRE_TEMP47="0.45",
        SPIRE_RELATION=str(d / ("edges.json" if kg else "off.json")),
        SPIRE_STREAM=str(stream),
        VECLIB_MAXIMUM_THREADS="1",
    )
    if audit:
        env.update(SPIRE_COUNTS48="1", SPIRE_AUDIT44="1", SPIRE_ROUTES47="1")
    if head == "split":
        env["SPIRE_GATE52"] = "1"
    if cfg:
        env["SPIRE_BLIND51"] = ",".join(map(str, cfg))
    return cmd, env


def collect(key, h, s, stream=STREAM):
    cmd, env = setup(key, h, s, stream=stream)
    run = subprocess.run(cmd, env=env, capture_output=True, timeout=180, check=False)
    if run.returncode:
        raise RuntimeError((key, h, s, run.stderr[-500:]))
    g = json.loads(run.stdout)
    audit = list(map(json.loads, run.stderr.splitlines()))
    choices = [x for x in audit if isinstance(x, list) and len(x) != 4]
    steps = [x for x in audit if isinstance(x, list) and len(x) == 4]
    telemetry = counts([x for x in audit if isinstance(x, dict)])
    if (
        [x[0] for x in steps] != list(range(g["end"]))
        or g["retry"]
        or g["practice"]
        or (not ARMS[key][3] and g["probes51"])
    ):
        raise ValueError("missing steps or interventions")
    r = {
        "hero": h,
        "opening": s,
        "stream": stream,
        "floor": g["floor"],
        "cap": int("cap" in g),
        "steps": g["end"],
        "probes": len(g["probes51"]),
        **evaluate(g),
    }
    return r, g, choices, telemetry, steps
