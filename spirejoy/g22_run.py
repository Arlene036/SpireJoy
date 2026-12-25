"""Paired full-run test with separate intervention, reward and tower controls."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g19_run as runner
import g21_run as prior
from g21_collect import BASE, FRESH, HOLD, ROLES, TRAIN, digest, lock_actor, pin
from g22_fit import MODELS, validate
from g22_sample import OUT

TEST = list(range(112303000, 112303500)) + list(range(112901000, 112901500))
EXTRA = TEST[:64] + TEST[500:564]
FOLDER = OUT / "test"
MAIN = ("guide", "win", "standard")
ACTORS = {**MODELS, "off": MODELS["guide"], "heavy": MODELS["guide"], "soft": BASE}
PAIRS = [("guide", b) for b in ACTORS if b != "guide"] + [
    ("standard", "win"),
    ("standard", "soft"),
    ("win", "soft"),
    ("heavy", "off"),
]


def design():
    if len(set(TEST)) != 1000 or set(TEST) & set(TRAIN + HOLD + FRESH + prior.TEST):
        raise ValueError("opening overlap")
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
    if k == "soft":
        return prior.relation(k)
    r = validate("guide" if k in ("off", "heavy") else k)
    if k == "off":
        return {**r, "scale": 0.0, "gain": 0.0, "lambda": 0.0}
    if k == "heavy":
        return {**r, "lambda": 2 * r["lambda"]}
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
