"""A fixed cross of combat policies and draft corrections for the same openings."""

import json
import os
import subprocess
from pathlib import Path

from g44_data import PRE
from g44_play import routes
from g45_play import base
from g45_play import model as reference
from g45_runner import BIN
from g46_data import OLD, OUT
from joyrm.scratch27 import evaluate
from v8_collect import digest

# Actor, battle correction, draft correction. The no-bias test is separate.
ARMS = {
    "win46": ("random44", None, None),
    "joy46": ("joy44", None, None),
    "strict46": ("strict44", None, None),
    "start46": ("joint44", "tactical", None),
    "control46": ("joint44", "tactical", "original"),
    "oldBoth46": ("early", None, "original"),
    "newOld46": ("early", None, "swap"),
    "paired46": ("joint44", "tactical", "swap"),
    "blend46": ("joint44", "tactical", "blend"),
    "blind46": ("joint44", "tactical", "blind"),
    "off46": ("joint44", "tactical", "swap"),
    "finishControl46": ("joint44", "finish", "original"),
    "finish46": ("joint44", "finish", "swap"),
}
HEADS = {
    "original": OLD / "direct",
    "tactical": OLD / "tactical",
    **{
        k: OUT
        / "heads"
        / k
        / ("blind" if k == "blind" else "tactical" if k == "finish" else "direct")
        for k in ("swap", "blind", "blend", "finish", "win", "replay")
    },
}


def actor(key):
    src = ARMS[key][0]
    if src == "early":
        return PRE, base("joint44")[1], PRE, None
    return base(src)


def model(key):
    src, t, d = ARMS[key]
    comp = routes(actor(key))
    expected = json.loads(Path("results/graph44.json").read_text())["locks"]
    if comp != expected["draft44" if src == "early" else src]["model"]:
        raise ValueError("unverified checkpoint")
    ids = {}
    for k in (t, d):
        if k:
            root = HEADS[k]
            row = json.loads((root / "training.json").read_text())
            ids[k] = digest(root / "model.json")
            if ids[k] != row["model"] or any(
                digest(Path(f)) != v for f, v in row["files"].items()
            ):
                raise ValueError("head or trainer changed")
            if k not in ("original", "tactical") and row["study"] != k:
                raise ValueError("incorrect study")
            if k == d:
                ids["content"] = digest(OLD / "content.json")
                if ids["content"] != row["source"]["content_hash"]:
                    raise ValueError("static content changed")
    if key == "control46" and (
        reference("joint45")["extra"]["direct"] != ids["original"]
        or reference("joint45")["extra"]["tactical"] != ids["tactical"]
    ):
        raise ValueError("control changed")
    return {"source": comp, "extra": ids, "off": key == "off46"}


def collect(key, hero, s, stream, *, save=None):
    _, t, d = ARMS[key]
    b, draft, turn, choice = actor(key)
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
        env["SPIRE_TURN45"] = str(HEADS[t] / "model.json")
    if d:
        env.update(
            SPIRE_DRAFT45=str(HEADS[d] / "model.json"),
            SPIRE_STATIC45=str(OLD / "content.json"),
        )
    if key == "off46":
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
