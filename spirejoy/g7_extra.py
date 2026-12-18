"""Verify the stronger training arm without changing the frozen primary comparison."""

import json
import time

import numpy as np

from g4_probe import movement, response
from g5_eval import paired
from g6_probe import complete, conditional
from g7_eval import DEST, evaluate
from g7_high import EXTRA, HIGH, NAME, PLAN
from g7_probe import check_live, network, prepare, scores
from g7_run import ARMS, OUT, ROLES, ROOT, STARTS, model, write
from kg_monitor import contexts
from kg_panel import fixed


def probe():
    import torch

    torch.set_num_threads(3)
    meta, ix, pairs = contexts()
    rows = list(fixed())
    k = np.stack([v for _, v in meta])
    full = complete(rows, ix, pairs, k)
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(full, meta, strict=True)
    ]
    view = prepare(meta, menus, False)
    net, w = network(HIGH)
    if model(NAME)["projection"] != w.tolist():
        raise ValueError("projection")
    p = np.stack(scores(view, net, w, PLAN["scale"]))
    bare = np.stack(scores(view, net))
    base = np.stack(scores(view, network("edgeplain")[0]))
    np.savez_compressed(
        OUT / "extra.npz", fixed=p[: len(rows)], fixed_off=bare[: len(rows)]
    )
    return {
        h: {
            "context": conditional(p, pairs[h]),
            "off": movement(bare[idx], p[idx], k[idx]),
            "relative": response(p - base, k, pairs[h]),
            "retained": response(bare - base, k, pairs[h]),
            "live": check_live(NAME, h),
        }
        for h, idx in ix.items()
    }


def main():
    ARMS[NAME] = HIGH
    info = json.loads((ROOT / HIGH / "summary.json").read_text())
    reference = json.loads((ROOT / "embed7" / "summary.json").read_text())
    if (
        any(
            info[k] != reference[k]
            for k in ("collection", "start", "inputs", "model", "graph", "data")
        )
        or json.loads((OUT / "fixed-plan.json").read_text()) != PLAN
    ):
        raise ValueError("wrong start")
    results = probe()
    print(results, flush=True)
    for _ in range(450):
        if DEST.is_file() and all(
            (OUT / NAME / f"{h}-{s}.gz").exists() for h in ROLES for s in STARTS
        ):
            break
        time.sleep(2)
    initial = json.loads(DEST.read_text())
    cells, rows = {}, {}
    for k in [NAME, *PLAN["reference"]]:
        cells[k], rows[k] = evaluate(k, initial["community"])
        if k != NAME and cells[k] != initial["cells"][k]:
            raise ValueError("drift")
    comparison = {}
    for h in (*ROLES, "all"):
        comparison[h] = {}
        for ref in PLAN["reference"]:
            comparison[h][NAME + "-" + ref] = paired(
                {NAME: rows[NAME], "plain": rows[ref]},
                ROLES if h == "all" else [h],
                STARTS,
            )[NAME + "-plain"]
    write(
        EXTRA,
        {
            "plan": PLAN,
            "train": info,
            "probe": results,
            "cells": cells,
            "paired": comparison,
        },
    )


if __name__ == "__main__":
    main()
