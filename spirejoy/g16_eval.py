"""Pair equal-budget policy updates and measure their first divergent pick."""

import json
import sys
from pathlib import Path

from g6_eval import COLS
from g15_collect import ROLES, ROOT, digest, write
from g15_eval import differences, evaluate, evidence
from g15_fit import STEPS
from g16_fit import CONFIG, provenance, verified
from g16_run import (
    ARMS,
    EXTRA,
    OUT,
    PAIRS,
    PRIMARY,
    TEST,
    config,
    lock,
    protocol,
    starts,
)

DEST = Path("results/graph16.json")


def verify():
    if protocol() != json.loads((OUT / "protocol.json").read_text()):
        raise ValueError("wrong evaluation plan")
    summaries = {
        k: verified(k)
        if k in CONFIG
        else json.loads((ROOT / ARMS[k] / "summary.json").read_text())
        for k in ARMS
    }
    for k, v in summaries.items():
        r = config(k)
        for field in (
            "start",
            "sampling",
            "data",
            "labels",
            "rm",
            "coverage",
            "coefficient",
            "sources",
        ):
            if v[field] != summaries["standard"][field]:
                raise ValueError(("unequal update", k, field))
        if (
            digest(ROOT / ARMS[k] / "joint.pt") != v["weights"]
            or len(v["history"]) != STEPS + 1
            or v["payment"] != ("W" if k == "win" else "JoyRM17")
            or r["lambda"]
            != (
                0
                if k in {"off", "strongOff", "standardOff", "internal", "zero"}
                else 5
                if k in {"strong", "baselineStrong"}
                else 3.5
            )
            or v["initial"]["max_log_error"] > 0.003
            or any(m["usage"]["max_skip_error"] > 2e-5 for m in v["history"])
        ):
            raise ValueError(("protocol failure", k))
    return {
        k: {**v, "suffix": provenance(k) if k in CONFIG else None}
        for k, v in summaries.items()
        if k not in ("off", "strongOff", "standardOff")
    }


def main(small):
    training = verify()
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    rows = {}
    table = {}
    for k in ARMS:
        table[k], rows[k] = evaluate(
            k, ref, (lock(k), config(k), EXTRA if small else starts(k))
        )
    sets = {h: [h] for h in ROLES}
    sets["all"] = ROLES
    diff = {
        k: differences(rows, v, pairs=PAIRS, panels=(EXTRA, TEST))
        for k, v in sets.items()
    }
    write(
        Path("results/graph16-subset.json") if small else DEST,
        {
            "plan": protocol(),
            "cells": table,
            "community": ref,
            "paired": diff,
            "paired_columns": COLS,
            "train": training,
            "subset_only": small,
        },
    )


if __name__ == "__main__":
    if "--evidence" in sys.argv:
        evidence(
            arms=PRIMARY, panel=TEST, folder=OUT / "test", relation=config, edition=16
        )
    else:
        main("--small" in sys.argv)
