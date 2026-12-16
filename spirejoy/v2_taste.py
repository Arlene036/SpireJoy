"""Read-only audit of archived disagreements. No optimization."""

import json

from v2_env import ROOT, load
from v2_train import sample


# (case, zero-based decision in verified replay, floor, rejected action index).
def examples():
    data = []
    for seed, j, floor, a in json.loads((ROOT / "objections.json").read_text()):
        d = load(ROOT / "review" / f"Silent-{seed}.gz")
        p = d["path"][j]
        assert p["selected"] == a and p["floor"] == floor and p["type"] == 10
        data.append((sample(d, j), a, seed))
    return data
