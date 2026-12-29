"""Estimate repeatability of action advantages in the actual training forks.

Equal weight per menu and uniform action contrasts within a menu. Bootstrap
whole training batches to keep the two draws and all alternatives together.
The data come from an evolving actor. Intervals describe this training run.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g81_repeat import METRICS, independent, summarize
from g81_repeat import measure as measure_acts
from g82_play import BASE, KEYS, PRE, STEPS
from joyrm.continuation82 import consecutive
from v8_collect import digest


def measure(row):
    v = np.asarray(row["values"], float).reshape(2, row["options"], 6)
    v[:, :, 2] = [[consecutive(a[5], a[0]) for a in group] for group in v]
    return measure_acts(dict(row, values=v))


def main():
    docs = {}
    for arm in KEYS:
        log = BASE / arm / "train.jsonl"
        data = list(map(json.loads, log.read_text().splitlines()))
        if len(data) != STEPS:
            raise ValueError("incomplete training")
        cells = defaultdict(list)
        counts = defaultdict(int)
        seen = 0
        for step in data[PRE:]:
            group = {h: np.zeros((len(METRICS), 2)) for h in HEROES}
            for row in step["outcomes"]:
                h = row["hero"]
                seen += 1
                group[h] += measure(row)
                counts[h] += 1
            for h, x in group.items():
                cells[h].append(x)
        observed = sum(r["observed_drafts"] for r in data[PRE:])
        if seen != sum(r["used_drafts"] for r in data[PRE:]):
            raise ValueError("not all drafts matched")
        docs[arm] = {
            "history": digest(log),
            "observed": observed,
            "counts": dict(counts),
            "direct": {
                h: {
                    key: independent(
                        [
                            r
                            for b in data[PRE:]
                            for r in b["outcomes"]
                            if r["hero"] == h and (key == "all" or r["phase"] == key)
                        ]
                    )
                    for key in ("draft", "early", "middle", "late", "all")
                }
                for h in HEROES
            },
            "heroes": {
                h: {
                    ("consecutive" if k == "acts" else k): v
                    for k, v in summarize(cells[h]).items()
                }
                for h in HEROES
            },
        }
    result = {"code": digest(Path(__file__)), "arms": docs}
    Path("results/graph82-repeat.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
