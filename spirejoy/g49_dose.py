"""Post-hoc sensitivity analysis on the primary openings. No refitting."""

import sys

from g49_eval import play
from g49_play import ARMS

EXTRA = {"x16_49": 16.0, "x64_49": 64.0}


def install():
    for key, scale in EXTRA.items():
        ARMS[key] = ("joint", "fromboss", True, scale, 1.0)


if __name__ == "__main__":
    install()
    for name in EXTRA:
        play(name, int(sys.argv[1]))
