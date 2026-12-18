"""Two disjoint development panels. Preserve the unopened final panel."""

import argparse
import json

from canopy_trial import DEV
from cohort_fit import actors as previous
from cohort_fit import check_eval as reference
from mesh_rewards import ROOT
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest
from wake_observe import BINARY

FRESH = range(97320000, 97320128)
PANELS = {"dev": DEV, "fresh": FRESH}


def actors(label):
    if label == "mesh":
        from mesh_fit import verify

        return verify()
    return previous(label)


def folder(panel, label):
    if label != "mesh" and panel == "dev":
        return reference(label)
    return ROOT / f"{panel}-{label}"


def check(panel, label):
    d = folder(panel, label)
    starts = PANELS[panel]
    if (
        not set(FRESH).isdisjoint((*CAL, *PANEL, *TEST, *DEV))
        or json.loads((d / "config.json").read_text())
        != ["trace-eval", *map(digest, [BINARY, *actors(label)]), list(starts)]
        or {p.stem for p in d.glob("*.gz")}
        != {f"{h}-{s}" for h in ROLES for s in starts}
    ):
        raise ValueError("unverified paired panel")
    return d


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("label", choices=("binary", "mesh", "cohort"))
    cli.add_argument("--jobs", type=int, default=6)
    a = cli.parse_args()
    actor = actors(a.label)
    collect(
        folder(a.panel, a.label),
        actor[:2],
        PANELS[a.panel],
        "trace-eval",
        a.jobs,
        actor=BINARY,
        draft=actor[-1],
    )
    print("verified", check(a.panel, a.label))
