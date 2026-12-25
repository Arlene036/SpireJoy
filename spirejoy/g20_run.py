"""Fresh paired A10 panel. The relation probe is absent at inference."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g19_run as base
from g15_collect import ROOT
from g17_collect import TRAIN as FIRST
from g18_collect import ROLES, TRAIN, digest, write
from g19_fit import validated as previous

OUT = Path("runs/g20")
FOLDER = OUT / "test"
TEST = list(range(110303000, 110303500)) + list(range(110901000, 110901500))
EXTRA = TEST[:64] + TEST[500:564]
# Unseen fork openings are reserved for evaluating the auxiliary classifier.
HOLD = list(range(110017000, 110017032))
MAIN = ("guide", "standard", "win")
ACTORS = {
    "guide": "g20_typed",
    "standard": base.ACTORS["guide"],
    "win": base.ACTORS["win"],
    "off": "g20_typed",
    "shuffle": "g20_shuffle",
    "plain": "g20_plain",
}
PAIRS = [
    ("guide", "standard"),
    ("guide", "win"),
    ("standard", "win"),
    ("guide", "off"),
    ("guide", "plain"),
    ("guide", "shuffle"),
    ("plain", "standard"),
    ("shuffle", "standard"),
]


def design():
    if len(set(TEST + HOLD)) != 1032 or set(TEST + HOLD) & set(
        TRAIN + FIRST + base.TEST + base.OLD
    ):
        raise ValueError("duplicate seeds")
    return {
        "test": TEST,
        "subset": EXTRA,
        "fork_test": HOLD,
        "actors": ACTORS,
        "main": list(MAIN),
        "pairs": list(map(list, PAIRS)),
        "engine": digest(base.BIN),
        "play": digest(Path(base.__file__)),
        "runner": digest(Path(__file__)),
        "mode": "greedy",
    }


def relation(k):
    if k == "standard":
        return previous("guide")
    if k == "win":
        return base.relation(k)
    from g20_fit import validated

    r = validated(ACTORS[k].removeprefix("g20_"))
    if k == "off":
        return {**r, "lambda": 0.0, "gain": 0.0, "scale": 0.0}
    return r


def pin(path, obj):
    if path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"mismatched run metadata {path}")
    else:
        write(path, obj)


def prepare(k):
    folder = FOLDER / k
    folder.mkdir(parents=True, exist_ok=True)
    pin(OUT / "evaluation.json", design())
    pin(folder / "relation.json", relation(k))
    lock = {
        "selection": digest(OUT / "evaluation.json"),
        "actor": digest(ROOT / ACTORS[k] / "summary.json"),
        "head": digest(folder / "relation.json"),
    }
    pin(folder / "lock.json", lock)
    return digest(folder / "lock.json")


def run(jobs, keys):
    from unittest.mock import patch

    if not set(keys) <= set(ACTORS) or len(set(keys)) != len(keys):
        raise ValueError("unknown or repeated actors")
    for k in keys:
        prepare(k)
    with (
        patch.multiple(base, FOLDER=FOLDER, ACTORS=ACTORS),
        ThreadPoolExecutor(jobs) as pool,
    ):
        for seeds in (EXTRA, [s for s in TEST if s not in EXTRA]):
            tasks = [
                (k, h, s)
                for s in seeds
                for h in ROLES
                for k in keys
                if k in MAIN or s in EXTRA
            ]
            list(pool.map(base.play, tasks))


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2:] or list(ACTORS))
