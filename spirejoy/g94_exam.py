"""Recheck complete fights on the same held entrances, independent of deck selection."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import g91_exam as exam
from g26_eval import HEROES, encode
from g94_play import BASE, PAIRS, TEST, settings, stamp
from v8_collect import digest

STANDARD = (
    "binary",
    "practice",
    "wide",
    "full",
    "practice_four",
    "wide_four",
    "full_four",
    "practice_net",
    "wide_net",
    "full_net",
)
COLD = ()
ACTORS = (*STANDARD, *COLD)
CONTRASTS = [p for p in PAIRS if set(p) <= set(STANDARD)] + [
    (k, exam.origin(k)) for k in COLD
]
OUTPUT = Path("results/graph94-exam.json")


def read(key, workers=0):
    with patch.multiple(
        exam,
        BASE=BASE,
        ACTORS=ACTORS,
        COLD=COLD,
        TEST=TEST,
        settings=settings,
        stamp=stamp,
    ):
        rows = exam.read(key, workers)
    if key in ("practice_four", "practice_net"):
        old = Path("runs/g93") / (key.removesuffix("_four") + ".exam")
        if rows != list(map(json.loads, old.read_text().splitlines()[1:])):
            raise ValueError("control drift")
    return rows


def summary():
    games = {k: read(k) for k in ACTORS}

    def group(h=None, act=None):
        rows = {
            k: [r for r in v if h is None or (r["hero"] == h and r["act"] == act)]
            for k, v in games.items()
        }
        with patch.object(exam, "CONTRASTS", CONTRASTS):
            return exam.aggregate(rows)

    result = {
        "source": digest(Path(__file__)),
        "reader": digest(Path("g91_exam.py")),
        "hold": digest(exam.HOLD),
        "locks": {k: stamp(exam.origin(k)) for k in ACTORS},
        "all": group(),
        "heroes": {h: {a: group(h, a) for a in (1, 2)} for h in HEROES},
    }
    OUTPUT.write_text(encode(result) + "\n")


if __name__ == "__main__":
    n = int(sys.argv[1])
    if n:
        for k in sys.argv[2:]:
            read(k, n)
    else:
        summary()
