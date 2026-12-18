"""Supplement the locked replication with a separate inference-only control."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g5_eval import CELLS, ROLES, digest, evaluate, paired, weights, write
from g5_holdout import SEEDS, TEST, episode, manifest


def main(jobs):
    label, mode = CELLS["inference"]
    extra = TEST / "inference"
    extra.mkdir(parents=True, exist_ok=True)
    lock = manifest()
    write(TEST / "lock.json", lock)
    lock["policies"]["inference"] = [label, mode, list(map(digest, weights(label)))]
    write(extra / "lock.json", lock)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(episode, [("inference", h, s) for s in SEEDS for h in ROLES]))

    community = json.loads(Path("results/graph4.json").read_text())["community"]
    table, rows = {}, {}
    for k in ("inference", "both"):
        table[k], rows[k] = evaluate(*CELLS[k], TEST / k, False, community, SEEDS)
    write(
        Path("results/graph5-extra.json"),
        {
            "manifest": lock,
            "cells": table,
            "paired": paired(rows, ROLES, SEEDS),
            "columns": [
                "wins_per_start",
                "high_per_win",
                "high_per_start",
                "mean_return",
                "win_with_transfer_per_start",
            ],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=6)
    main(cli.parse_args().jobs)
