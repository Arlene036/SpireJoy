"""Two existing development panels. Always pair full trajectories on identical starts."""

import argparse
import json
from functools import lru_cache

import joy14_eval
from joy14_eval import PANELS
from joy16_observe import BINARY, ROOT
from v9_collect import ROLES, collect, digest


@lru_cache
def actors(label):
    if label == "joy16":
        from joy16_fit import verify

        return verify()
    return joy14_eval.actors(label)


def folder(panel, label):
    if label == "joy16":
        return ROOT / f"{panel}-{label}"
    return joy14_eval.folder(panel, label)


@lru_cache
def check(panel, label):
    if label != "joy16":
        return joy14_eval.check(panel, label)
    d = folder(panel, label)
    if json.loads((d / "config.json").read_text()) != [
        "trace-eval",
        *map(digest, [BINARY, *actors(label)]),
        list(PANELS[panel]),
    ] or {p.stem for p in d.glob("*.gz")} != {
        f"{h}-{s}" for h in ROLES for s in PANELS[panel]
    }:
        raise ValueError("unexpected policy or incomplete panel")
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--panel", choices=PANELS)
    a = parser.parse_args()
    files = actors("joy16")
    for panel in [a.panel] if a.panel else PANELS:
        collect(
            folder(panel, "joy16"),
            files[:2],
            PANELS[panel],
            "trace-eval",
            a.jobs,
            actor=BINARY,
            draft=files[-1],
        )
        print("verified", check(panel, "joy16"))
