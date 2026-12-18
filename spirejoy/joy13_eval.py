"""Paired v0.111.0 evaluation. Exact zone observation in both sets and both policies."""

import argparse
import json
from pathlib import Path

import cadence_eval
from cadence_eval import OBSERVER, PANELS
from v9_collect import ROLES, collect, digest

ROOT = Path("runs/joy13")


def actors(label):
    if label == "joy13":
        from joy13_fit import verify

        return verify()
    return cadence_eval.actors(label)


def folder(panel, label):
    return (
        ROOT / f"{panel}-{label}"
        if label == "joy13"
        else cadence_eval.folder(panel, label)
    )


def check(panel, label):
    if label != "joy13":
        return cadence_eval.check(panel, label)
    d = folder(panel, label)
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
    cli.add_argument("label", choices=("joy13", "binary"))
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
