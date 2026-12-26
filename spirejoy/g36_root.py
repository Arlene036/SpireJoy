"""Supplementary victory-only control from the random root on all primary openings."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, identity
from g28_eval import contrast
from g35_eval import METRICS
from g35_graph import play
from g35_report import cell, load_vocab
from g35_strict import MODELS
from g36_design import TEST
from g36_eval import read
from g36_report import save


def main(workers):
    root = MODELS["victory"]
    reference = json.loads(Path("results/graph35-fresh.json").read_text())
    if identity(root) != reference["models"]["victory"] or identity(root) != identity(
        MODELS["random"]
    ):
        raise ValueError("victory control changed")
    vocab = load_vocab()
    pre = read("pre")
    cells = {}
    delta = {}
    with ThreadPoolExecutor(workers) as pool:
        for h in HEROES:
            rows = list(pool.map(play, [(root, h, s) for s in TEST]))
            cells[h] = cell(rows, vocab)
            delta[h] = contrast(pre[h], rows, METRICS)
            print(
                h,
                cells[h]["wins"],
                cells[h]["act1"],
                cells[h]["means"]["floor"],
                flush=True,
            )
    save(
        "-root",
        {
            "n": len(TEST),
            "model": identity(root),
            "cells": cells,
            "pre_minus_root": delta,
        },
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
