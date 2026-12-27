"""Measure immediate card-specific effects on the same observed menus after fitting.

The community data only specify which rows to print. Training cannot import this file.
"""

import json
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import encode
from g70_effect import summarize
from g71_eval import file, read
from v8_collect import digest


def main():
    ref = Path("results/graph15.json")
    names = json.loads(ref.read_text())["community"]
    vocab = load_vocab()
    out = {
        "source": digest(Path(__file__)),
        "actor_records": digest(file("full")),
        "names": digest(ref),
        "heroes": {h: summarize(rs, vocab, names[h]) for h, rs in read("full").items()},
    }
    Path("results/graph71-effect.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
