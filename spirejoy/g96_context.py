"""Graph-free context probe with the fixed earlier matching rule."""

from pathlib import Path
from unittest.mock import patch

import torch

import g95_context as probe
from g26_eval import HEROES, encode
from g96_play import ARMS, KEYS, home, stamp
from v8_collect import digest


def main():
    torch.set_num_threads(1)
    with torch.no_grad(), patch.multiple(probe, ARMS=ARMS, KEYS=KEYS, home=home):
        out = {
            "source": digest(Path(__file__)),
            "method": digest(Path("g95_context.py")),
            "panel": digest(probe.PANEL_FILE),
            "actors": {k: stamp(k) for k in KEYS},
            "heroes": {h: probe.matched(h) for h in HEROES},
        }
    Path("results/graph96-context.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
