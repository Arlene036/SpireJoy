"""A10 greedy evaluation on independent openings with the archived graph decoder."""

import sys
from pathlib import Path
from unittest.mock import patch

import g19_run as engine
import g22_run as runner
from g21_collect import BASE, FRESH, HOLD, ROLES, TRAIN, digest, lock_actor, pin
from g22_run import TEST as ARCHIVED
from g23_fit import MODELS, validate
from g23_sample import OUT

TEST = list(range(113303000, 113303500)) + list(range(113901000, 113901500))
EXTRA = TEST[:64] + TEST[500:564]
MAIN = ("guide", "win", "joint")
ACTORS = {**MODELS, "off": MODELS["guide"], "heavy": MODELS["guide"], "soft": BASE}
PAIRS = [("guide", k) for k in ACTORS if k != "guide"] + [
    ("joint", "win"),
    ("heavy", "off"),
]
FOLDER = OUT / "test"


def design():
    if len(set(TEST)) != 1000 or set(TEST) & set(
        TRAIN + FRESH + HOLD + ARCHIVED + runner.prior.TEST
    ):
        raise ValueError("overlapping experiment")
    return {
        "plan": digest(Path("GRAPH23_PLAN.md")),
        "main": list(MAIN),
        "actors": ACTORS,
        "test": TEST,
        "subset": EXTRA,
        "pairs": list(map(list, PAIRS)),
        "runner": digest(Path(__file__)),
        "driver": digest(Path(runner.__file__)),
        "play": digest(Path(engine.__file__)),
        "engine": digest(engine.BIN),
        "mode": "greedy",
    }


def relation(k):
    if k == "soft":
        return runner.prior.relation(k)
    cfg = validate("guide" if k in ("off", "heavy") else k)
    if k == "off":
        return {**cfg, "scale": 0.0, "gain": 0.0, "lambda": 0.0}
    if k == "heavy":
        return {**cfg, "lambda": 2 * cfg["lambda"]}
    return cfg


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


def config():
    return {
        "ACTORS": ACTORS,
        "MAIN": MAIN,
        "PAIRS": PAIRS,
        "TEST": TEST,
        "EXTRA": EXTRA,
        "FOLDER": FOLDER,
        "ROLES": ROLES,
        "OUT": OUT,
        "design": design,
        "prepare": prepare,
        "relation": relation,
    }


def run(n, keys, small=False):
    # runner.run calls prepare for every actual arm and patches the engine's runtime paths.
    with patch.multiple(runner, **config()):
        runner.run(n, keys, small)


if __name__ == "__main__":
    run(
        int(sys.argv[1]),
        [k for k in sys.argv[2:] if k != "--small"] or list(ACTORS),
        "--small" in sys.argv,
    )
