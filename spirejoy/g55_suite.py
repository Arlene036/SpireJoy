"""Extend the locked comparison with a combat-only reference removal control."""

import sys

from g55_eval import play
from g55_play import ARMS, Actor

ARMS.update(open=Actor("raw", "open"), oplan=Actor("team", "open"))

if __name__ == "__main__":
    for key in sys.argv[2:]:
        play(key, int(sys.argv[1]))
