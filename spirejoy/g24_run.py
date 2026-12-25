"""A10 greedy evaluation on independent openings with the archived graph decoder."""

import sys
from pathlib import Path
from unittest.mock import patch

import g19_run as engine
import g22_run as runner
from g21_collect import FRESH, HOLD, ROLES, TRAIN, digest, lock_actor, pin
from g22_run import TEST as ARCHIVED
from g23_fit import validate as archived
from g23_run import TEST as PREVIOUS
from g24_fit import MODELS, validate
from g24_sample import OUT

TEST = list(range(114303000, 114303500)) + list(range(114901000, 114901500))
EXTRA = TEST[:64] + TEST[500:564]
MAIN = ("guide", "win", "random", "broad")
ACTORS = {
    **MODELS,
    "off": MODELS["guide"],
    "heavy": MODELS["guide"],
    "broad": "g23_guide",
}
PAIRS = [("guide", k) for k in ACTORS if k != "guide"] + [
    ("random", "win"),
    ("heavy", "off"),
]
FOLDER = OUT / "test"


def design():
    if len(set(TEST)) != 1000 or set(TEST) & set(
        TRAIN + FRESH + HOLD + PREVIOUS + ARCHIVED + runner.prior.TEST
    ):
        raise ValueError("overlapping experiment")
    return {
        "plan": digest(Path("GRAPH24_PLAN.md")),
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
    if k == "broad":
        return archived("guide")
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
