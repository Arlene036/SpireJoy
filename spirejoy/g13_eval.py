"""Paired policy evaluation. Keep the reference and the terminal reward fixed."""

import json
from pathlib import Path

import numpy as np

from g5_eval import paired
from g6_eval import COLS
from g7_eval import evaluate
from g7_margin import tabulate
from g9_collect import ROLES, ROOT, digest, write
from g11_eval import wait_for
from g12_boost import validate
from g12_collect import OUT as SOURCE
from g12_eval import verify as original
from g13_fit import ALPHA, CONFIG, GAIN
from g13_matched import KEY, PLAN, matched, verify_matched
from g13_run import ARMS, BIN, OUT, PAIRS, TEST, config, lock, protocol

DEST = Path("results/graph13.json")


def verify():
    _, rm = original()
    _, train = validate()
    if json.loads((OUT / "protocol.json").read_text()) != protocol():
        raise ValueError("changed panel")
    for key, (joy, local) in CONFIG.items():
        meta = json.loads((ROOT / ARMS[key] / "summary.json").read_text())
        head = config(key)
        ref = train["boost" if joy else "bwin"]
        if (
            any(
                ref[f] != meta[f]
                for f in ("start", "payment", "blind", "sample", "adaptive", "data")
            )
            or any(digest(Path(p)) != v for p, v in meta["sources"].items())
            or head["gain"] != meta["gain"]
            or meta["gain"] != GAIN * (2 if key == "amp" else 1)
            or meta["local"] != local
            or meta["key"] != key
            or meta["coefficient"] != ALPHA
            or len(meta["history"]) != len(ref["history"])
            or meta["history"][0]["max_log_error"] > 0.003
            or meta["history"][0]["usage"] != ref["history"][0]["usage"]
            or any(
                sum(d["changed"] for d in row["roles"]) != row["usage"]["changed"]
                for row in meta["history"]
            )
        ):
            raise ValueError(("training mismatch", key))
        train[key] = meta
    train[KEY] = verify_matched()
    return train, rm


def differences(rows, heroes):
    # Seeds alternate between ranges. Reorder before paired stratified resampling.
    series = {k: {h: v[h][::2] + v[h][1::2] for h in heroes} for k, v in rows.items()}
    out = {}
    for a, b in PAIRS + [("amp", KEY), (KEY, "binary")]:
        value = paired(
            {"test": series[a], "plain": series[b]}, heroes, TEST[::2] + TEST[1::2]
        )["test-plain"]
        if not np.isfinite(value).all():
            raise ValueError("undefined difference")
        out[a + "-" + b] = value
    return out


def main():
    ref = json.loads(Path("results/graph12.json").read_text())["community"]
    cells, rows = {}, {}
    with matched():
        models = dict(ARMS)
    for k in models:
        for s in TEST:
            for h in ROLES:
                wait_for(OUT / k / f"{h}-{s}.gz")
        with matched():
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
            "matched": json.loads(PLAN.read_text()),
            "paired": diff,
            "paired_columns": COLS,
            "train": train,
            "reward": rm,
            "sim": digest(BIN),
            "sampling": json.loads((SOURCE / "sampling.json").read_text()),
        },
    )
    write(Path("results/graph13-margins.json"), tabulate(models, OUT, TEST))


if __name__ == "__main__":
    main()
