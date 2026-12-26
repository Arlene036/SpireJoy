"""Frozen design and provenance for the scratch training factorial."""

from pathlib import Path

from g56_policy import hashes as parent
from v8_collect import digest

BASE = Path("runs/g57")
START = 154100000
ARMS = ("victory", "strict", "course", "distill", "full")


def hashes():
    h = parent()
    for f in ("g57_policy.py", "g57_train.py", "g26_train.py", "GRAPH57_PLAN.md"):
        h["code"][f] = digest(Path(f))
    return h


def path(arm, step):
    return BASE / arm / f"step{step}"


def progress(r, t):
    c = r["cleared"]
    return (1 - t) * min(1, c / 4) + t * 0.5 * (min(1, c / 10) + r["acts"] / 2)


def shaped(data, t):
    def target(r):
        return dict(r, joy=r["joy"] + 0.6 * progress(r, t))

    return [
        (
            target(r),
            [
                dict(a, branches=[target(q) for q in a["branches"]])
                if "branches" in a
                else a
                for a in rows
            ],
        )
        for r, rows in data
    ]
