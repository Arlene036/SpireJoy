"""Exploratory crossed inference controls after observing the take-gate failure."""

import sys

from g47_eval import play
from g47_play import ARMS

PROBES = {
    "carry47": ("paired46", "rank", None, "boss", 1.0),
    "carryOff47": ("paired46", "rank", 0.0, "boss", 1.0),
    "carryUnit47": ("paired46", "rank", 1.0, "boss", 1.0),
    "carryHeavy47": ("paired46", "rank", 4.0, "boss", 1.0),
    "carryCool47": ("paired46", "rank", None, "boss", 0.45),
}


def install():
    for k, v in PROBES.items():
        if ARMS.setdefault(k, v) != v:
            raise ValueError("inconsistent crossed control")


if __name__ == "__main__":
    install()
    for key in PROBES:
        play(key, int(sys.argv[1]))
