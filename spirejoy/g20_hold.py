"""New, never-trained menu clusters. Each legal alternative receives both streams."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import g18_collect as old
from g20_run import HOLD, OUT, ROLES, pin

CHECK = OUT / "hold"


def sample(jobs):
    if old.plan() != json.loads((old.OUT / "plan.json").read_text()):
        raise ValueError("unmatched rollout worker")
    folder = CHECK / "guide"
    folder.mkdir(parents=True, exist_ok=True)
    pin(
        CHECK / "plan.json",
        {"sampler": old.digest(old.OUT / "plan.json"), "seeds": HOLD},
    )
    tasks = [("guide", h, s) for s in HOLD for h in ROLES]
    with patch.object(old, "OUT", CHECK), ThreadPoolExecutor(jobs) as pool:
        hashes = list(pool.map(old.sample, tasks))
    pin(
        folder / "inputs.json",
        {f"{h}-{s}": v for (_, h, s), v in zip(tasks, hashes, strict=True)},
    )


if __name__ == "__main__":
    sample(int(sys.argv[1]))
