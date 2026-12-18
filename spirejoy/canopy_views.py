"""Canopy policy inference, aggregate evaluation and local-only replay explorer."""

import json
import sys

from canopy_collect import OUT, ROOT
from canopy_data import load
from joyrm.reuse import ReuseRewardModel
from judge_cards import describe
from judge_views import cli_main
from recur_examples import render, snapshot
from v9_collect import ROLES, digest, read


def gallery():
    model = ReuseRewardModel()
    sample = {r: [] for r in ROLES}
    for h in load(held=True):
        p = OUT / (h["key"] + ".gz")
        if digest(p) != h["games"]:
            raise ValueError("changed episode file")
        games = read(p)[-4:]
        rows = []
        for j, (g, payoff) in enumerate(zip(games, h["payoffs"], strict=True)):
            if (
                g["fork"] != [h["idx"], h["act"], 3, j, 4]
                or [g["won"], model(g)] != payoff
            ):
                raise ValueError("wrong gallery stream")
            rows.append(describe(g, model))
        sample[h["key"].split("-")[0]].append(({**snapshot(h), "stream": 3}, rows))
    n = json.loads((ROOT / "check.json").read_text())["partitions"]["held"]["won"]
    render(sample, root=ROOT, count=36, expected_wins=n)


if __name__ == "__main__":
    if sys.argv[1:] == ["gallery"]:
        gallery()
    else:
        cli_main("canopy")
