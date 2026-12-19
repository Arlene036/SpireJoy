"""Secondary evaluation of aligned training after inspecting the fixed menus."""

import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g15_eval import COLS, differences, evaluate
from g15_probe import verify
from g16_factorial import (
    GAIN,
    START,
    WEIGHT,
    aligned,
    fit,
    load,
    network,
    panel,
    training,
    training_data,
)
from g16_run import (
    BIN,
    EXTRA,
    OUT,
    ROLES,
    ROOT,
    TEST,
    check,
    config,
    digest,
    read,
    weights,
    write,
)
from kg_fit import actor_files

NAME = "g16_aligned"
KEY = "aligned"
BASE = ROOT / NAME
EVAL = OUT / "test" / KEY
AUDIT = Path("results/graph16-factorial.json")


def receipt():
    return {
        "factorial": digest(AUDIT),
        "update": digest(Path("g16_factorial.py")),
        "script": digest(Path(__file__)),
        "actors": [digest(x) for x in actor_files(BASE)],
        "relation": digest(BASE / "relation.json"),
        "state": digest(BASE / "joint.pt"),
        "binary": digest(BIN),
        "panel": TEST,
        "secondary": True,
    }


def export(history, net, w, gate, edge, mixer, scale):
    import torch

    original = json.loads(AUDIT.read_text())["history"]["3.5-3.5"]
    for actual, known in zip(history, original, strict=True):
        if actual["panel"] != known["panel"]:
            raise ValueError("changed fixed choices")
        np.testing.assert_allclose(actual["values"], known["values"], atol=1e-6, rtol=0)
    BASE.mkdir(exist_ok=True)
    for i, f in enumerate(actor_files(BASE)):
        net.export(f, i == 1, NAME, draft=i == 2)
    torch.save(
        {
            "edge": edge.detach(),
            "model": net.state_dict(),
            "adapter": w.detach(),
            "gate": gate.detach(),
            "mixer": mixer.detach(),
        },
        BASE / "joint.pt",
    )
    write(
        BASE / "relation.json",
        {
            "rotate": False,
            "gain": GAIN,
            "edge": edge.tolist(),
            "projection": w.tolist(),
            "scale": scale,
            "gate": gate.tolist(),
            "mixer": mixer.tolist(),
            "lambda": WEIGHT,
        },
    )
    write(BASE / "summary.json", receipt())


def relation():
    if receipt() != json.loads((BASE / "summary.json").read_text()):
        raise ValueError("changed matched actor")
    return json.loads((BASE / "relation.json").read_text())


def play(job):
    hero, seed = job
    f = EVAL / f"{hero}-{seed}.gz"
    head = EVAL / "relation.json"
    r = json.loads(head.read_text())
    if f.is_file():
        check(read(f)[0], r)
        return
    a, c, d = weights(NAME)
    raw = subprocess.check_output(
        [BIN, a, c, hero, str(seed), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(head), VECLIB_MAXIMUM_THREADS="1"),
    )
    check(json.loads(raw), r)
    tmp = f.with_suffix(".pending")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(f)
    print(hero, seed, flush=True)


def report(seeds, valid):
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    cells, rows = {}, {}
    controls = ("guide", "win", "off", "zero")
    for k in (KEY, *controls):
        spec = relation() if k == KEY else config(k)
        path = OUT / "test" / k
        if json.loads((path / "relation.json").read_text()) != spec:
            raise ValueError("different actor setting")
        cells[k], rows[k] = evaluate(k, ref, (path, spec, seeds))
    comparisons = {
        k: differences(rows, roles, pairs=[(KEY, c) for c in controls], panels=(seeds,))
        for k, roles in [("all", ROLES), *[(h, [h]) for h in ROLES]]
    }
    suffix = "-subset" if seeds == EXTRA else ""
    write(
        Path(f"results/graph16-aligned{suffix}.json"),
        {
            "plan": receipt(),
            "subset_only": seeds == EXTRA,
            "cells": cells,
            "paired": comparisons,
            "paired_columns": COLS,
            "parity": valid,
        },
    )


def main():
    import torch

    torch.set_num_threads(2)
    if not (BASE / "summary.json").exists():
        net = network(START)[0]
        old = training_data(training(load(net), "graph"), None, 2)
        fork = [b for b in old if not b["route"]]
        fit(aligned(net), fork, panel(), WEIGHT, WEIGHT, export=export)
    EVAL.mkdir(parents=True, exist_ok=True)
    write(EVAL / "relation.json", relation())
    for seeds in (EXTRA, TEST):
        with ThreadPoolExecutor(5) as jobs:
            list(
                jobs.map(
                    play,
                    [
                        (h, s)
                        for s in seeds
                        if seeds == EXTRA or s not in EXTRA
                        for h in ROLES
                    ],
                )
            )
        valid = {
            h: verify(
                KEY,
                h,
                actors={KEY: NAME},
                relation=relation(),
                folder=EVAL.parent,
                seed=TEST[0],
            )
            for h in ROLES
        }
        report(seeds, valid)


if __name__ == "__main__":
    main()
