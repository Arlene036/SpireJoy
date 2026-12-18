"""Paired policy evaluation. Keep the reference and the terminal reward fixed."""

import json
from pathlib import Path

import numpy as np

from g5_eval import paired
from g6_eval import COLS
from g7_eval import evaluate
from g7_margin import tabulate
from g9_collect import ROLES, ROOT, digest, weights, write
from g11_eval import check_training as earlier
from g11_eval import wait_for
from g12_collect import MORE, plan
from g12_collect import protocol as sampling
from g12_fit import CONFIG
from g12_run import ARMS, BIN, OUT, PAIRS, TEST, config, lock, protocol

DEST = Path("results/graph12.json")


def verify():
    previous, rm = earlier()
    schedule = plan()
    sample = OUT / "sampling.json"
    if (
        json.loads(sample.read_text()) != sampling(schedule)
        or json.loads((OUT / "protocol.json").read_text()) != protocol()
    ):
        raise ValueError("changed sample or test")
    extra = {k: digest(MORE / (k + ".gz")) for k in schedule}
    train = {}
    for key, (joy, adaptive, blind) in CONFIG.items():
        meta = json.loads((ROOT / ARMS[key] / "summary.json").read_text())
        info = meta["data"].copy()
        head = config(key)
        if (
            info.pop("adaptive") != extra
            or info.pop("sampling") != digest(sample)
            or info.pop("protocol") != digest(Path("runs/g11/extra/protocol.json"))
            or info.pop("extra")
            != {k: digest(Path("runs/g11/extra", k + ".gz")) for k in schedule}
            or info.pop("files")
            != {k: digest(Path("runs/g9/suffixes", k + ".gz")) for k in schedule}
            or info != previous["deep"]["data"]
            or any(digest(Path(p)) != v for p, v in meta["sources"].items())
            or meta["actors"] != list(map(digest, weights(ARMS[key])))
            or meta["start"] != previous["joy"]["start"]
            or meta["sample"] != previous["joy"]["sample"]
            or meta["adaptive"] != adaptive
            or adaptive != ("mixer" in head)
            or meta["payment"] != ("JoyRM16" if joy else "W")
            or meta["blind"] != blind
            or meta["key"] != key
            or meta["history"][0]["max_log_error"] > 0.003
        ):
            raise ValueError(("training mismatch", key))
        train[key] = meta
    return train, rm


def differences(rows, heroes):
    # Seeds alternate between ranges. Reorder before paired stratified resampling.
    series = {k: {h: v[h][::2] + v[h][1::2] for h in heroes} for k, v in rows.items()}
    out = {}
    for a, b in PAIRS:
        value = paired(
            {"test": series[a], "plain": series[b]}, heroes, TEST[::2] + TEST[1::2]
        )["test-plain"]
        if not np.isfinite(value).all():
            raise ValueError("undefined difference")
        out[a + "-" + b] = value
    return out


def main():
    ref = json.loads(Path("results/graph11.json").read_text())["community"]
    cells, rows = {}, {}
    for k in ARMS:
        for s in TEST:
            for h in ROLES:
                wait_for(OUT / k / f"{h}-{s}.gz")
        cells[k], rows[k] = evaluate(k, ref, panel=(lock(k), config(k), TEST))
    train, rm = verify()
    diff = {h: differences(rows, [h]) for h in ROLES}
    diff["all"] = differences(rows, ROLES)
    write(
        DEST,
        {
            "cells": cells,
            "community": ref,
            "plan": protocol(),
            "paired": diff,
            "paired_columns": COLS,
            "train": train,
            "reward": rm,
            "sim": digest(BIN),
            "sampling": json.loads((OUT / "sampling.json").read_text()),
        },
    )
    write(Path("results/graph12-margins.json"), tabulate(ARMS, OUT, TEST))


if __name__ == "__main__":
    main()
