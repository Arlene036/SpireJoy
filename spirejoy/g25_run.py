"""Fresh matched openings for two frozen controls and the root credit treatment."""

import sys
from pathlib import Path
from unittest.mock import patch

import g19_run as engine
import g22_run as runner
import g24_run as old
from g21_collect import FRESH, HOLD, ROLES, TRAIN, digest, lock_actor, pin

OUT = Path("runs/g25")
FOLDER = OUT / "test"
TEST = list(range(115303000, 115303500)) + list(range(115901000, 115901500))
EXTRA = TEST[:64] + TEST[500:564]
MAIN = ("win", "guide", "credit")
ACTORS = {
    "win": old.ACTORS["win"],
    "guide": old.ACTORS["guide"],
    "credit": "g25_credit",
}
PAIRS = [("credit", "guide"), ("credit", "win"), ("guide", "win")]


def design():
    prior = (
        TRAIN
        + HOLD
        + FRESH
        + old.TEST
        + old.PREVIOUS
        + old.ARCHIVED
        + runner.prior.TEST
    )
    if len(set(TEST)) != 1000 or set(TEST).intersection(prior):
        raise ValueError("opening overlap")
    return {
        "plan": digest(Path("GRAPH25_PLAN.md")),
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
    spec = old.relation("guide")
    if k == "credit":
        from g25_fit import validate

        actual = validate()
    else:
        actual = old.relation(k)
    if actual != spec or actual["lambda"] != 3.5:
        raise ValueError("different graph")
    return actual


def prepare(k):
    path = FOLDER / k
    path.mkdir(parents=True, exist_ok=True)
    pin(OUT / "evaluation.json", design())
    pin(path / "relation.json", relation(k))
    pin(
        path / "lock.json",
        {
            "design": digest(OUT / "evaluation.json"),
            "policy": lock_actor(ACTORS[k]),
            "relation": digest(path / "relation.json"),
        },
    )
    return digest(path / "lock.json")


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


def run(jobs, keys):
    with patch.multiple(runner, **config()):
        runner.run(jobs, keys)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:] or list(ACTORS))
