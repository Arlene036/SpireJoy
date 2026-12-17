"""Collect a new generation after BOTH towers have changed.

Parallel on-policy sources for a later fit. Never combine rows between sources.
The win checkpoint can initialize a second paired comparison on identical data.
The rule checkpoint tests what changes with a policy-specific combat executor.
"""

import argparse
import json
from collections import Counter

from axis_fit import ROOT
from axis_trial import DEV
from prism_cache import verify_draws
from prism_collect import BINARY, TRAIN
from prism_collect import DEV as OTHER
from soft_fit import actor_files
from span_fit import ROOT as PARENT
from span_fit import validate
from stride_data import HOLD
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest, read
from v9_data import decode

OPENINGS = range(97060000, 97060128)
SOURCES = ("binary", "span")


def actors(label):
    if label not in SOURCES or set(OPENINGS).intersection(
        (*TEST, *PANEL, *CAL, *TRAIN, *HOLD, *DEV, *OTHER)
    ):
        raise ValueError("wrong source or split")
    validate(label)
    return actor_files(PARENT / label)


def audit(label):
    folder = ROOT / ("next-" + label)
    expected = ["train", *map(digest, [BINARY, *actors(label)]), list(OPENINGS)]
    if json.loads((folder / "config.json").read_text()) != expected:
        raise ValueError("source changed")
    counts = {k: Counter() for k in ROLES}
    for k in ROLES:
        for s in OPENINGS:
            p = folder / f"{k}-{s}.gz"
            (g,) = read(p)
            rows = list(decode(p.with_suffix(".bin")))
            if (
                g["start"]
                or g["end"] != len(rows)
                or p.with_suffix(".bin.h").stat().st_size != len(rows) * 1028
            ):
                raise ValueError("incomplete trajectory")
            which, _ = verify_draws(k, s, rows, g)
            counts[k].update(
                games=1,
                won=int(g["won"]),
                decisions=len(rows),
                draft=int((which == 0).sum()),
                build=int((which == 1).sum()),
                combat=int((which == 2).sum()),
            )
    return {"actors": expected[2:5], "program": expected[1], "counts": counts}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=SOURCES)
    cli.add_argument("--jobs", type=int, default=3)
    a = cli.parse_args()
    b, c, d = actors(a.label)
    collect(
        ROOT / ("next-" + a.label),
        [b, c],
        OPENINGS,
        "train",
        a.jobs,
        actor=BINARY,
        draft=d,
    )
    data = audit(a.label)
    print(data["counts"], flush=True)
    (ROOT / ("next-" + a.label + ".json")).write_text(json.dumps(data, indent=2) + "\n")
