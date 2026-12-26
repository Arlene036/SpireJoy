"""Route an immutable scratch actor and the optional combat/draft corrections."""

import json
import os
import subprocess
from pathlib import Path

from g44_play import OUT as PREVIOUS
from g44_play import POLICIES, routes
from g45_data import OUT
from g45_runner import BIN
from joyrm.scratch27 import evaluate
from v8_collect import digest

ARMS = {
    "win45": ("random44", None, None),
    "joy45": ("joy44", None, None),
    "strict45": ("strict44", None, None),
    "parent45": ("joint44", None, None),
    "turn45": ("joint44", "tactical", None),
    "relative45": ("joint44", "relative", None),
    "clear45": ("joint44", "clear", None),
    "mixed45": ("joint44", "mixed", None),
    "draft45": ("joint44", None, "direct"),
    "blind45": ("joint44", None, "blind"),
    "shift45": ("joint44", None, "shift"),
    "joint45": ("joint44", "tactical", "direct"),
    "off45": ("joint44", "tactical", "direct"),
    "combinedBlind45": ("joint44", "tactical", "blind"),
}


def base(name):
    if name in ("joy44", "strict44"):
        p = PREVIOUS / name[:-2]
        return (p, p, p, None)
    return POLICIES[name]


def model(key):
    old, t, d = ARMS[key]
    comp = routes(base(old))
    if (
        comp
        != json.loads(Path("results/graph44.json").read_text())["locks"][old]["model"]
    ):
        raise ValueError("incorrect policy")
    ids = {}
    for kind in (t, d):
        if not kind:
            continue
        record = json.loads((OUT / kind / "training.json").read_text())
        ids[kind] = digest(OUT / kind / "model.json")
        if ids[kind] != record["model"] or any(
            digest(Path(f)) != v for f, v in record["files"].items()
        ):
            raise ValueError("unverified head")
        if d == kind:
            ids["content"] = digest(OUT / "content.json")
            if ids["content"] != record["source"]["content_hash"]:
                raise ValueError("static features changed")
    return {"source": comp, "extra": ids, "off": key == "off45"}


def collect(key, hero, s, stream, *, save=None):
    old, t, d = ARMS[key]
    b, draft, turn, choice = base(old)
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(draft / "edges.json"),
        SPIRE_STREAM=str(stream),
        SPIRE_AUDIT44="1",
    )
    if choice:
        env["SPIRE_CHOICE44"] = str(choice)
    if t:
        env["SPIRE_TURN45"] = str(OUT / t / "model.json")
    if d:
        env.update(
            SPIRE_DRAFT45=str(OUT / d / "model.json"),
            SPIRE_STATIC45=str(OUT / "content.json"),
        )
    if key == "off45":
        env["SPIRE_ZERO45"] = "1"
    blob = subprocess.run(
        [
            BIN,
            b / "build.e2ew",
            turn / "combat.e2ew",
            hero,
            str(s),
            "trace-cal" if save else "cal",
            save or "-",
            "--draft",
            draft / "build.e2ew",
        ],
        env=env,
        capture_output=True,
        check=False,
        timeout=180,
    )
    if blob.returncode:
        raise RuntimeError(blob.stderr[-1200:])
    g = json.loads(blob.stdout)
    r = {
        "hero": hero,
        "opening": s,
        "stream": stream,
        "floor": g["floor"],
        "cap": int("cap" in g),
        "steps": g["end"],
        **evaluate(g),
    }
    return r, g, list(map(json.loads, blob.stderr.splitlines()))
