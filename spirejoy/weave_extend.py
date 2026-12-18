"""Independent openings from the same parent for measuring generalization.

Include the complete delayed-event snapshots in the first pass. Do not
modify a saved checkpoint or touch the locked test openings.
"""

import argparse
import json
from collections import Counter

from axis_rollout import CAL, DEV, HOLD, OPENINGS, OTHER, PANEL, TEST, TRAIN, actors
from flux_observe import BINARY
from prism_cache import verify_draws
from relay_trial import DEV as CURRENT
from v9_collect import ROLES, collect, digest, read
from v9_data import decode
from weave_capture import ROOT
from weave_fit import config

FRESH = range(97080000, 97080128)
EXTRA = ROOT / "fresh"


def check():
    if set(FRESH).intersection(
        (*CAL, *DEV, *HOLD, *OPENINGS, *OTHER, *PANEL, *TEST, *TRAIN, *CURRENT)
    ):
        raise ValueError("overlap")
    files = actors("binary")
    if digest(BINARY) != config()["observer"]:
        raise ValueError("different observer")
    return files


def audit():
    meta = ["train", *map(digest, [BINARY, *check()]), list(FRESH)]
    if json.loads((EXTRA / "config.json").read_text()) != meta:
        raise ValueError("changed source")
    counts = {r: Counter() for r in ROLES}
    for seed in FRESH:
        for role in ROLES:
            log = EXTRA / f"{role}-{seed}.gz"
            (g,) = read(log)
            rows = list(decode(log.with_suffix(".bin")))
            if (
                g["start"]
                or len(rows) != g["end"]
                or log.with_suffix(".bin.h").stat().st_size != 1028 * len(rows)
            ):
                raise ValueError("incomplete trajectory")
            route, _ = verify_draws(role, seed, rows, g)
            counts[role].update(
                games=1,
                wins=int(g["won"]),
                decisions=len(rows),
                menus=sum(
                    1
                    for i, r in enumerate(rows)
                    if route[i] == 0 and r["n_classes"] > 1
                ),
            )
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    b, c, d = check()
    collect(EXTRA, [b, c], FRESH, "train", args.jobs, actor=BINARY, draft=d)
    print("verified", audit(), flush=True)
