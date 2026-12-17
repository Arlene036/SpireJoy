"""Additional independent openings with four common policy streams per reward menu."""

import argparse
import json
from pathlib import Path

from horizon_collect import BINARY, TRAIN
from soft_fit import actor_files, validated
from switch_collect import ALT
from v9_collect import CAL, PANEL, TEST, collect, digest

ROOT = Path("runs/delta")
FRESH = range(96896000, 96896008)
DEV = range(96897000, 96897064)


def actors():
    validated("soft_win")
    zones = [set(x) for x in (TRAIN, FRESH, DEV, CAL, PANEL, TEST)]
    if sum(map(len, zones)) != len(set.union(*zones)):
        raise ValueError("split collision")
    return actor_files(ALT)


def verify():
    expected = ["train", *map(digest, [BINARY, *actors()]), list(FRESH)]
    if json.loads((ROOT / "train/config.json").read_text()) != expected:
        raise ValueError("unexpected policy or openings")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=7)
    b, c, d = actors()
    collect(
        ROOT / "train",
        [b, c],
        FRESH,
        "train",
        p.parse_args().jobs,
        actor=BINARY,
        draft=d,
    )
    verify()
