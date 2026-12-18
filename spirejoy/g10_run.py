"""Same-start, deterministic, separate graph switches for both characters."""

import json
from pathlib import Path

from g9_collect import ROOT, digest

OUT = Path("runs/g10")
WORK = OUT / "build"
BIN = WORK / "target/release/examples/message10"
TEST = [100000000 + offset + i for i in range(64) for offset in (228000, 641000)]
ARMS = {
    "win": "win9",
    "late": "wide9",
    "binary": "binary10",
    "early": "early10",
    "cut": "early10",
    "off": "early10",
    "strong": "strong10",
    "strongcut": "strong10",
    "strongoff": "strong10",
    "boost": "early10",
}
KEYS = tuple(ARMS)
GAIN = {"binary": 16.0, "early": 16.0, "strong": 32.0}


def policy(k):
    p = ROOT / ARMS[k]
    if (
        digest(p / "relation.json")
        != json.loads((p / "summary.json").read_text())["relation"]
    ):
        raise ValueError("stale adapter")
    r = json.loads((p / "relation.json").read_text())
    if k in ("off", "strongoff"):
        r["scale"] = 0.0
    if k in ("cut", "strongcut", "off", "strongoff"):
        r["gain"] = 0.0
    if k == "boost":
        r["gain"] *= 2
    return r
