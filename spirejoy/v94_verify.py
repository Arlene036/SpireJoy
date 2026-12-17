"""Confirm every archived comparison trajectory against the current evaluation actor."""

import fcntl
import json
from pathlib import Path

from v9_collect import PANEL, PARENT, ROOT, collect, read, weights
from v91_collect import SOURCE

OUT = Path("runs/v94")


def verify_panel(label, model, archived, jobs=4):
    old = json.loads((archived / "config.json").read_text())
    here = OUT / "reference" / label
    tasks = collect(here, weights(model), PANEL, "eval", jobs)
    new = json.loads((here / "config.json").read_text())
    if old[0] != new[0] or old[2:] != new[2:]:
        raise ValueError("archived panel settings differ")
    for _, _, path in tasks:
        if read(archived / path.name) != read(path):
            raise ValueError(f"{label} archived evaluation changed at {path.name}")
    return {"original": old[1], "current": new[1], "identical": len(tasks)}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "reference.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = {
            "V8-B": verify_panel("V8-B", PARENT, ROOT / "pilot/V8-B"),
            "V9": verify_panel("V9", SOURCE, ROOT / "quick-4/V9"),
        }
        (OUT / "verified.json").write_text(json.dumps(data, indent=2) + "\n")
        print(data)
