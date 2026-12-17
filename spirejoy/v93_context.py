"""Screen only public training states for coverage of mechanism combinations."""

import fcntl
from pathlib import Path

from v9_collect import ROLES, collect, weights
from v91_collect import SOURCE

OUT = Path("runs/v93")
STARTS = range(96520000, 96520032)


def census():
    # Explicitly schedule zero interventions. This mode retains every natural
    # reward menu token so context is measured before the offer is accepted.
    no_branches = {(r, s): [] for s in STARTS for r in ROLES}
    tasks = collect(
        OUT / "census", weights(SOURCE), STARTS, "train", 6, menus=no_branches
    )
    return tasks


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "census.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        census()
