"""Pair the two new fits with the same two no-entropy development panels."""

import argparse
import json
from functools import lru_cache

import joy16_eval as prev
from joy16_eval import BINARY, PANELS
from joy17_fit import LABELS, ROOT, verify
from v9_collect import ROLES, collect, digest

ALL = ("binary", "joy16", *LABELS)


@lru_cache
def actors(label):
    return verify(label) if label in LABELS else prev.actors(label)


@lru_cache
def check(panel, label):
    if label not in LABELS:
        return prev.check(panel, label)
    d = ROOT / f"{panel}-{label}"
    if json.loads((d / "config.json").read_text()) != [
        "trace-eval",
        *map(digest, [BINARY, *actors(label)]),
        list(PANELS[panel]),
    ] or {p.stem for p in d.glob("*.gz")} != {
        f"{h}-{s}" for h in ROLES for s in PANELS[panel]
    }:
        raise ValueError("unexpected policy or incomplete panel")
    return d


def run(panel, label, jobs):
    files = actors(label)
    collect(
        ROOT / f"{panel}-{label}",
        files[:2],
        PANELS[panel],
        "trace-eval",
        jobs,
        actor=BINARY,
        draft=files[-1],
    )
    print("verified", check(panel, label), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=7)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--label", choices=LABELS)
    a = parser.parse_args()
    for p in [a.panel] if a.panel else PANELS:
        for k in [a.label] if a.label else LABELS:
            run(p, k, a.jobs)
