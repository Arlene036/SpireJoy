"""Secondary extension after the request for a direct comparison to a graph-free update."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g15_eval import COLS, differences, evaluate
from g16_run import EXTRA, OUT, ROLES, TEST, config, digest, lock, play, write


def main():
    plan = {
        "requested_after_subset_started": True,
        "actor": "zero15",
        "initial_panel": EXTRA,
        "extended_panel": TEST,
        "protocol": digest(OUT / "protocol.json"),
        "code": digest(Path(__file__)),
    }
    write(OUT / "extension.json", plan)
    lock("zero")
    with ThreadPoolExecutor(3) as jobs:
        list(
            jobs.map(
                play, [("zero", h, s) for s in TEST if s not in EXTRA for h in ROLES]
            )
        )
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    cells, rows = {}, {}
    for k in ("zero", "guide", "off"):
        cells[k], rows[k] = evaluate(k, ref, (lock(k), config(k), TEST))
    pairs = [("guide", "zero"), ("off", "zero")]
    comparisons = {
        k: differences(rows, v, pairs=pairs, panels=(TEST,))
        for k, v in [("all", ROLES), *[(h, [h]) for h in ROLES]]
    }
    write(
        Path("results/graph16-zero.json"),
        {"cells": cells, "plan": plan, "paired": comparisons, "paired_columns": COLS},
    )


if __name__ == "__main__":
    main()
