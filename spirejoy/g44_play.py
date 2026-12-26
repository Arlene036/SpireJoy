"""Routed inference. A tuple names the non-draft, draft, turn and selection weights."""

import json
import os
import subprocess

from g26_eval import identity
from g43_design import POLICIES as OLD
from g44_data import OUT, PRE
from g44_runner import BIN
from joyrm.scratch27 import evaluate
from v8_collect import digest

D = OUT / "draft"
T = OUT / "turn"
C = OUT / "choice"
Z = OLD["random43"]
POLICIES = {
    "random44": (Z, Z, Z, None),
    "parent44": (PRE, PRE, PRE, None),
    "shared44": (D, D, PRE, None),
    "draft44": (PRE, D, PRE, None),
    "choice44": (PRE, PRE, PRE, C),
    "turn44": (PRE, PRE, T, PRE),
    "combat44": (PRE, PRE, T, C),
    "joint44": (PRE, D, T, C),
    "clear44": (PRE, D, OUT / "turn_clear", OUT / "choice_clear"),
}


def routes(p):
    b, d, t, c = p
    return {
        "build": identity(b)["build"],
        "draft": identity(d)["build"],
        "combat": identity(t)["combat"],
        "choice": identity(c or t)["combat"],
        "edges": identity(d)["edges"],
        "numeric": digest(c / "numeric.json") if c and c != PRE else None,
    }


def collect(p, hero, s, stream, *, sample=False, save=None, scale=None):
    b, d, t, c = p
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(scale or d / "edges.json"),
        SPIRE_STREAM=str(stream),
    )
    if c:
        env["SPIRE_CHOICE44"] = str(c if c != PRE else OUT / "unchanged")
    if not sample:
        env["SPIRE_AUDIT44"] = "1"
    blob = subprocess.run(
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
        env=env,
        capture_output=True,
        check=True,
        timeout=180,
    )
    g = json.loads(blob.stdout)
    r = dict(
        hero=hero,
        opening=s,
        stream=stream,
        floor=g["floor"],
        cap=int("cap" in g),
        steps=g["end"],
        **evaluate(g),
    )
    return r, g, list(map(json.loads, blob.stderr.splitlines()))
