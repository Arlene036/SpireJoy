"""Replicate the short-window experiment. Only compare equal exposure in the sensitivity split."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g70_signal import compare
from g71_panel import COUNT, REPS, ROOT, START
from g71_play import stamp
from v8_collect import digest


def eligible(row):
    obs = row["observed"]
    if len(obs) != REPS * len(row["take"]) or any(v not in (0, 1, 2, 3) for v in obs):
        raise ValueError("invalid exposure")
    return all(v == 3 for v in obs)


def matched_returns(row):
    # pay() stores each axis divided by fights reached. Restore the training
    # denominator of three for each action and continuation individually.
    eligible(row)
    obs = np.asarray(row["observed"]).reshape(REPS, len(row["take"]))
    values = np.array(row["returns"], dtype=float, copy=True)
    if values.shape != (*obs.shape, 9):
        raise ValueError("misaligned branch returns")
    values[:, :, -3:] *= obs[:, :, None] / 3
    return values


def summary(items):
    return {
        "n": len(items),
        "gain": {
            k: {q: paired([r[k][q] for r in items]) for q in a}
            for k, a in items[0].items()
        }
        if items
        else {},
    }


def main():
    ready = stamp("full")
    ref = Path("results/graph71-panel.json")
    panel = json.loads(ref.read_text())
    out = {"code": digest(Path(__file__)), "panel": digest(ref), "by_hero": {}}
    for h in HEROES:
        data = []
        complete = []
        per_fight = []
        count = Counter()
        for s in range(START, START + COUNT):
            row = json.loads((ROOT / f"{h}-{s}.json").read_text())
            if (row["hero"], row["opening"], row["source"]["actor"]) != (h, s, ready):
                raise ValueError("inconsistent menu")
            if row["status"] == "ok":
                x = compare(matched_returns(row))
                per_fight.append(compare(row["returns"]))
                data.append(x)
                count.update(row["observed"])
                if eligible(row):
                    complete.append(x)
        if len(data) != panel["heroes"][h]["n"]:
            raise ValueError("panel drift")
        out["by_hero"][h] = {
            **summary(data),
            "complete": summary(complete),
            "per_observed_fight": summary(per_fight),
            "observed": count,
        }
    Path("results/graph71-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
