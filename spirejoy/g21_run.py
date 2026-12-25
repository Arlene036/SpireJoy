"""Paired full-run test with separate intervention, reward and tower controls."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g19_run as runner
import g20_run as prior
from g21_collect import (
    BASE,
    EXTRA,
    OLD,
    OUT,
    ROLES,
    ROOT,
    TEST,
    digest,
    lock_actor,
    pin,
)
from g21_fit import validate

FOLDER = OUT / "test"
MAIN = ("guide", "win", "soft", "reference")
ACTORS = {
    "guide": "g21_joint",
    "win": "g21_win",
    "soft": BASE,
    "reference": prior.ACTORS["win"],
    "parent": OLD,
    "combat": "g21_combat",
    "build": "g21_build",
    "off": "g21_joint",
}
PAIRS = [("guide", b) for b in ACTORS if b != "guide"] + [
    ("soft", "parent"),
    ("win", "soft"),
    ("combat", "soft"),
    ("build", "soft"),
    ("parent", "reference"),
    ("win", "reference"),
]


def design():
    return {
        "main": list(MAIN),
        "actors": ACTORS,
        "test": TEST,
        "subset": EXTRA,
        "pairs": list(map(list, PAIRS)),
        "play": digest(Path(runner.__file__)),
        "runner": digest(Path(__file__)),
        "engine": digest(runner.BIN),
        "mode": "greedy",
    }


def relation(k):
    if k == "reference":
        return prior.relation("win")
    if k == "parent":
        return prior.relation("guide")
    if k == "soft":
        path = ROOT / BASE
        head = json.loads((path / "relation.json").read_text())
        if head != prior.relation("guide") or json.loads(
            (path / "source.json").read_text()
        )["initial"] != lock_actor(OLD):
            raise ValueError("invalid scale control")
        return head
    r = validate(ACTORS[k])
    if k == "off":
        return {**r, "scale": 0.0, "gain": 0.0, "lambda": 0.0}
    return r


def prepare(k):
    folder = FOLDER / k
    folder.mkdir(exist_ok=True, parents=True)
    pin(OUT / "evaluation.json", design())
    pin(folder / "relation.json", relation(k))
    pin(
        folder / "lock.json",
        {
            "design": digest(OUT / "evaluation.json"),
            "policy": lock_actor(ACTORS[k]),
            "relation": digest(folder / "relation.json"),
        },
    )
    return digest(folder / "lock.json")


def run(jobs, keys, small=False):
    if not keys or not set(keys) <= set(ACTORS) or len(set(keys)) != len(keys):
        raise ValueError("unknown or repeated policies")
    for k in keys:
        prepare(k)
    with (
        patch.multiple(runner, FOLDER=FOLDER, ACTORS=ACTORS),
        ThreadPoolExecutor(jobs) as pool,
    ):
        panels = [EXTRA] if small else [EXTRA, [s for s in TEST if s not in EXTRA]]
        for panel in panels:
            tasks = [
                (k, h, s)
                for s in panel
                for h in ROLES
                for k in keys
                if k in MAIN or s in EXTRA
            ]
            list(pool.map(runner.play, tasks))


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        [k for k in sys.argv[2:] if k != "--small"] or list(ACTORS),
        "--small" in sys.argv,
    )
