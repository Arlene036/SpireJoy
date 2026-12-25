"""Post-evaluation exposure to every selected card name in the final two bosses.

No attempt to infer playability, trace an acquisition across copies or infer
that playing a card was optimal. Count repeated draws, but restrict units to
the original instance interval. Never imported by training.
"""

import json
from pathlib import Path
from unittest.mock import patch

import g23_usage as common
from effect_rules import load_vocab
from g21_collect import write
from g24_run import FOLDER, MAIN, OUT, ROLES, TEST, prepare


def evaluate(*args):
    with patch.multiple(common, FOLDER=FOLDER, TEST=TEST):
        return common.evaluate(*args)


def main():
    source = json.loads(Path("results/graph24.json").read_text())
    examples = []
    vocab = load_vocab()
    result = {}
    for actor in MAIN:
        if source["locks"][actor] != prepare(actor):
            raise ValueError("stale evaluation")
        result[actor] = {
            h: evaluate(actor, h, source["cells"][actor][h], vocab, examples)
            for h in ROLES
        }
    write(Path("results/graph24-usage.json"), result)
    write(OUT / "planner.json", examples)


if __name__ == "__main__":
    main()
