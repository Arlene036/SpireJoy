"""Reproduce three preselected development histories with direct caller provenance."""

import json
import subprocess

from joy14_eval import PANELS, actors, folder
from joy16_observe import BINARY, ROOT
from joy16_replay import strip
from v9_collect import read

CASES = (
    ("Silent", "joy14", 122, "22", 3),
    ("Silent", "binary", 123, "24", 7),
    ("Ironclad", "joy14", 10, "25", None),
)


def controls():
    dest = ROOT / "controls"
    dest.mkdir(exist_ok=True)
    for role, label, offset, fight, turn in CASES:
        files = actors(label)
        s = PANELS["dev"][offset]
        raw = subprocess.check_output(
            [BINARY, *files[:2], role, str(s), "trace-eval", "-", "--draft", files[-1]]
        )
        g = json.loads(raw)
        (old,) = read(folder("dev", label) / f"{role}-{s}.gz")
        if strip(g) != old:
            raise ValueError("control diverged")
        (dest / f"{offset}.json").write_bytes(raw)
        b = g["bosses"][fight]
        for j, source in b["resources"]:
            t, _, _, a = b["events"][j][1]
            if t == turn or (turn is None and source[0] == "hooks.rs"):
                print(label, role, offset, t, j, a, source, flush=True)


if __name__ == "__main__":
    controls()
