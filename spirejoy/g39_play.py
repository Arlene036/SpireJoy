"""One independent trajectory. No interventions or search on evaluation openings."""

import json
import os
import subprocess

from g39_build import BIN
from joyrm.scratch27 import evaluate


def collect(policy, hero, opening, stream):
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        SPIRE_STREAM=str(stream),
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_RELATION=str(policy / "edges.json"),
    )
    g = json.loads(
        subprocess.check_output(
            [
                BIN,
                policy / "build.e2ew",
                policy / "combat.e2ew",
                hero,
                str(opening),
                "cal",
                "-",
            ],
            env=env,
            timeout=180,
        )
    )
    return dict(
        hero=hero,
        opening=opening,
        stream=stream,
        floor=g["floor"],
        cap=int("cap" in g),
        steps=g["end"],
        **evaluate(g),
    ), g
