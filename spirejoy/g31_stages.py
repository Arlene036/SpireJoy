"""Independent terminal-only checkpoints, tested on the same starts."""

import sys

from g31_eval import POLICIES, run
from g31_rollout import OUT, STEPS

FRESH = {"random": 0, "half": STEPS // 2, "fresh": STEPS}


def register():
    POLICIES.update({k: OUT / "fresh" / f"step{i}" for k, i in FRESH.items()})


if __name__ == "__main__":
    register()
    for k in sys.argv[2:]:
        if k not in FRESH:
            raise ValueError(k)
        run(k, int(sys.argv[1]))
