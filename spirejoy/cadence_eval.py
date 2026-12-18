"""Paired v0.111.0 evaluation. Exact zone observation in both sets and both policies."""

import argparse
import json
from pathlib import Path

import mesh_eval
import mesh_observe
from canopy_trial import DEV
from mesh_observe import OBSERVER
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest

ROOT = Path("runs/cadence")
FRESH = range(97360000, 97360128)
PANELS = {"dev": DEV, "fresh": FRESH}


def actors(label):
    if label == "cadence":
        from cadence_fit import verify

        return verify()
    if label != "binary":
        raise ValueError("unknown actor")
    return mesh_eval.actors("binary")


def folder(panel, label):
    if panel == "dev" and label == "binary":
        return mesh_observe.check(label)
    return ROOT / f"{panel}-{label}"


def check(panel, label):
    d = folder(panel, label)
    if not set(FRESH).isdisjoint((*DEV, *mesh_eval.FRESH, *CAL, *PANEL, *TEST)):
        raise ValueError("panel overlap")
    if json.loads((d / "config.json").read_text()) != [
        "trace-eval",
        *map(digest, [OBSERVER, *actors(label)]),
        list(PANELS[panel]),
    ] or {p.stem for p in d.glob("*.gz")} != {
        f"{h}-{s}" for h in ROLES for s in PANELS[panel]
    }:
        raise ValueError("unexpected policy or incomplete panel")
    return d


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel", choices=PANELS)
    cli.add_argument("label", choices=("cadence", "binary"))
    cli.add_argument("--jobs", type=int, default=6)
    a = cli.parse_args()
    files = actors(a.label)
    collect(
        folder(a.panel, a.label),
        files[:2],
        PANELS[a.panel],
        "trace-eval",
        a.jobs,
        actor=OBSERVER,
        draft=files[-1],
    )
    print("verified", check(a.panel, a.label))
