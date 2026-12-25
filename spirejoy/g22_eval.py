"""Paired end-to-end evaluation. Pulse and Joy17 remain fixed across all three arms."""

import json
import sys
from pathlib import Path

import numpy as np

from g15_eval import COLS, differences, evaluate, evidence
from g15_probe import verify
from g16_overlap import PACKAGE
from g21_collect import read, write
from g21_observe import summarize
from g21_paired_wins import compare
from g22_reward import SCORES, utility
from g22_run import (
    ACTORS,
    EXTRA,
    FOLDER,
    MAIN,
    OUT,
    PAIRS,
    ROLES,
    TEST,
    design,
    digest,
    prepare,
    relation,
)

DEST = Path("results/graph22.json")


def check():
    if json.loads((OUT / "evaluation.json").read_text()) != design():
        raise ValueError("drift")
    return {k: prepare(k) for k in ACTORS}


def reward_summary(rows, ref):
    v = list(rows.values())
    w = np.array([r["wins"] for r in v])
    p = utility(w, [r["reward"] for r in v], ref)
    high = np.array([int(r["high"]) for r in v])
    if (high > w).any():
        raise ValueError("not a win")
    positive = p[high == 1]
    negative = p[(w == 1) & (high == 0)]
    gap = positive[:, None] - negative[None, :]
    return {
        "vs_pulse_auc_within_wins": float(((gap > 0) + 0.5 * (gap == 0)).mean())
        if gap.size
        else None,
        "above_half_high": int(high[p > 0.5].sum()),
        "mean": float(p.mean()),
        "wins_mean": float(p[w == 1].mean()) if w.sum() else None,
        "above_half": int((p > 0.5).sum()),
        "ceiling": int((p == 1).sum()),
    }


def transitions(rows, panel):
    # Each cell compares outcomes for one opening, not card-level observations.
    out = {}
    for a, b in PAIRS:
        if a not in MAIN or b not in MAIN:
            continue
        table = out[a + "-" + b] = {"rows": b, "columns": a}
        grouped = []
        for h in ROLES:
            pairs = [
                [
                    int(rows[k][h][s]["wins"]) + int(rows[k][h][s]["high"])
                    for k in (b, a)
                ]
                for s in panel
            ]
            table[h] = compare(pairs)
            grouped.extend(pairs)
        table["all"] = compare(grouped)
    return out


def report(small):
    locks = check()
    community = json.loads(Path("results/graph15.json").read_text())["community"]
    cal = json.loads(SCORES.read_text())
    cells, rows = {}, {}
    for k in ACTORS:
        seeds = EXTRA if small or k not in MAIN else TEST
        cells[k], rows[k] = evaluate(k, community, (FOLDER / k, relation(k), seeds))
        for h, c in cells[k].items():
            if c["runs"] != len(seeds):
                raise ValueError("incomplete test")
            c["rank_reward"] = reward_summary(rows[k][h], cal[h])
    contrasts = {
        key: differences(rows, roles, pairs=PAIRS, panels=(EXTRA, TEST))
        for key, roles in [("all", ROLES), *((h, [h]) for h in ROLES)]
    }
    write(
        Path("results/graph22-subset.json") if small else DEST,
        {
            "design": design(),
            "locks": locks,
            "subset_only": small,
            "cells": cells,
            "paired": contrasts,
            "transitions": transitions(rows, EXTRA if small else TEST),
            "paired_columns": COLS,
            "reward": digest(PACKAGE),
            "calibration": digest(SCORES),
        },
    )


def observations():
    locks = check()
    data = {}
    for k in ACTORS:
        seeds = TEST if k in MAIN else EXTRA
        data[k] = {
            h: summarize(read(FOLDER / k / f"{h}-{s}.gz")[0] for s in seeds)
            for h in ROLES
        }
    write(Path("results/graph22-observe.json"), {"locks": locks, "cells": data})


def parity():
    import torch

    torch.set_num_threads(2)
    check()
    write(
        Path("results/graph22-parity.json"),
        {
            k: {
                h: verify(
                    k,
                    h,
                    actors=ACTORS,
                    relation=relation(k),
                    folder=FOLDER,
                    seed=TEST[0],
                )
                for h in ROLES
            }
            for k in ACTORS
        },
    )


if __name__ == "__main__":
    if "--evidence" in sys.argv:
        check()
        evidence(
            arms=MAIN,
            panel=TEST,
            folder=FOLDER,
            switches=(),
            relation=relation,
            edition=22,
        )
        evidence(
            arms=tuple(ACTORS),
            panel=EXTRA,
            folder=FOLDER,
            switches=(("guide", "off"), ("heavy", "off")),
            relation=relation,
            edition="22-subset",
        )
    elif "--verify" in sys.argv:
        parity()
    elif "--observe" in sys.argv:
        observations()
    else:
        report("--small" in sys.argv)
