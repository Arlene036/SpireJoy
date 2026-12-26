"""Post-hoc paired checks after selecting the temperature on the separate panel."""

import sys

from g51_eval import play
from g51_extra import EXTRA
from g51_play import ARMS

MORE = ("cold51", "freeplan51")


def install():
    for k in MORE:
        if ARMS.setdefault(k, EXTRA[k]) != EXTRA[k]:
            raise ValueError("incorrect extra model")


install()
if __name__ == "__main__":
    for k in MORE:
        play(k, int(sys.argv[1]))
