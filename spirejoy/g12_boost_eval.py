"""Check the two increased-gain training arms against their matched controls."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g4_probe import movement
from g5_eval import paired
from g6_eval import COLS
from g6_probe import complete, conditional
from g7_eval import evaluate
from g9_collect import ROLES, write
from g11_eval import wait_for
from g11_support import validate as contrast
from g12_boost import CONTROL, GROUP, experiment, validate
from g12_probe import choices, effect, inputs, verify
from g12_run import OUT, TEST, config
from g12_support import gain, records
from g12_use import collect
from kg_monitor import contexts
from kg_panel import fixed

DEST = Path("results/graph12-boost.json")
CHECK = Path("results/graph12-boost-probe.json")


def predict(meta, menus):
    x = inputs(meta, menus)
    pred = {}
    for k in GROUP:
        for m, v in choices(x, k, ["full", "off"]).items():
            pred[k if m == "full" else k + "off"] = np.stack(v)
    return pred


def fresh():
    hashes = {}
    data = list(records(hashes))
    if hashes != json.loads(Path("results/graph12-branches.json").read_text())["files"]:
        raise ValueError("different validation draws")
    results = {h: {} for h in ROLES}
    for n in sorted({len(r[3]) for r in data}):
        batch = [x for x in data if len(x[3]) == n]
        scores = predict(
            [(r, np.zeros(n)) for _, r, *_ in batch], [r[2] for r in batch]
        )
        for j, (h, _, _, parent, y) in enumerate(batch):
            train_test = np.stack([y[:2].mean(0), y[2:4].mean(0), *y[4:]])
            for k, z in scores.items():
                v = contrast(train_test, parent.argmax(), {k: z[j].argmax()})[k]
                v.update(gain(y[4:], z[j]))
                results[h].setdefault(k, Counter()).update(v)
    return results


def fixed_test():
    meta, ix, pairs = contexts()
    original = list(fixed())
    k = np.stack([v for _, v in meta])
    rows = complete(original, ix, pairs, k)
    menus = [
        (item[4], r["opts"], r["act"]) for item, (r, _) in zip(rows, meta, strict=True)
    ]
    pred = predict(meta, menus)
    np.savez_compressed(
        OUT / "extra.npz", **{k: x[: len(original)] for k, x in pred.items()}
    )
    out = {h: {} for h in ROLES}
    with np.load(OUT / "fixed.npz") as prev:
        for a, b in CONTROL.items():
            for h in ROLES:
                x = pred[a]
                y = pred[a + "off"]
                i = ix[h]
                out[h][a] = {
                    "on": conditional(x, pairs[h]),
                    "off": conditional(y, pairs[h]),
                    "change": effect(y, x, pairs[h]),
                    "vs_off": movement(y[i], x[i], k[i]),
                    "vs_control": movement(prev[b][i], x[i], k[i]),
                    "vs_control_off": movement(
                        prev["off" if b == "joint" else b + "off"][i], y[i], k[i]
                    ),
                }
    return out


def probe():
    import torch

    torch.set_num_threads(2)
    manifest, _ = validate()
    with experiment():
        checks = {k: {h: verify(k, h) for h in ROLES} for k in GROUP}
        write(
            CHECK,
            {
                "plan": manifest,
                "parity": checks,
                "menus": fixed_test(),
                "branches": fresh(),
            },
        )


def main():
    manifest, training = validate()
    ref = json.loads(Path("results/graph11.json").read_text())["community"]
    seeds = TEST[::2] + TEST[1::2]
    stats, _ = collect(GROUP)
    cells, rows = {}, {}
    with experiment():
        for k in (*GROUP, *CONTROL.values()):
            for h in ROLES:
                for s in seeds:
                    wait_for(OUT / k / f"{h}-{s}.gz")
            cells[k], rows[k] = evaluate(k, ref, panel=(OUT / k, config(k), seeds))
    deltas = {}
    for a, b in [*CONTROL.items(), ("boost", "bwin")]:
        entry = deltas[a + "-" + b] = {}
        for h in [*ROLES, "all"]:
            heroes = ROLES if h == "all" else [h]
            entry[h] = paired({"test": rows[a], "plain": rows[b]}, heroes, seeds)[
                "test-plain"
            ]
            if not np.isfinite(entry[h]).all():
                raise ValueError("undefined delta")
    write(
        DEST,
        {
            "plan": manifest,
            "cells": cells,
            "train": training,
            "use": stats,
            "paired": deltas,
            "columns": COLS,
        },
    )


if __name__ == "__main__":
    if "--probe" in sys.argv:
        probe()
    else:
        main()
