"""Post-hoc removal of both learned mixer terms, keeping all graph inputs intact."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g19_run as run
from g7_probe import network
from g15_eval import differences, evaluate, evidence
from g15_model import predict, prepare
from g15_probe import inputs
from g18_fit import ROOT
from g19_run import ACTORS, EXTRA, FOLDER, OUT, ROLES, digest, relation, write
from v9_data import decode

PATH = FOLDER / "unmixed"
MODELS = {**ACTORS, "unmixed": ACTORS["guide"]}
ARMS = ("unmixed", "guide")


def spec(k):
    r = relation("guide")
    if k == "guide":
        return r
    if k != "unmixed":
        raise ValueError(k)
    return {**r, "mixer": np.zeros_like(r["mixer"]).tolist()}


def seal():
    PATH.mkdir(exist_ok=True)
    write(PATH / "relation.json", spec("unmixed"))
    write(
        PATH / "lock.json",
        {
            "code": digest(Path(__file__)),
            "runner": digest(Path(run.__file__)),
            "actor": digest(ROOT / MODELS["unmixed"] / "summary.json"),
            "design": digest(OUT / "evaluation.json"),
            "panel": EXTRA,
            "relation": digest(PATH / "relation.json"),
            "discovery": digest(Path("results/graph19-paths.json")),
        },
    )


def verify(h):
    import torch

    from loom_net import forward

    src = PATH / f"{h}-{EXTRA[0]}.gz"
    (g,) = run.read(src)
    dest = src.with_suffix(".bin")
    actor = ACTORS["guide"]
    a, c, d = run.weights(actor)
    live = json.loads(
        subprocess.check_output(
            [run.BIN, a, c, h, str(EXTRA[0]), "panel", dest, "--draft", d],
            env=dict(
                os.environ,
                SPIRE_RELATION=str(PATH / "relation.json"),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
    )
    meta, menus = [], []
    for x, p, y, r in zip(
        decode(dest), g["picks"], live["picks"], g["kg"], strict=True
    ):
        if p[:4] != y[:4] or x["a"] != p[3]:
            raise ValueError("diverging prefix")
        meta.append((x, np.zeros_like(x["logits"])))
        menus.append((r[1], p[2], p[0]))
    net, w = network(actor)
    state = torch.load(ROOT / actor / "joint.pt", weights_only=True, map_location="cpu")
    r = spec("unmixed")
    error = 0.0
    with torch.no_grad():
        for b in inputs(meta, menus)[0]:
            raw = forward(net, b)[0]
            q = prepare(
                net,
                b,
                w,
                state["gate"],
                r["scale"],
                state["edge"],
                r["gain"],
                torch.zeros_like(state["mixer"]),
                r["lambda"],
            )
            pred = predict(net, q, raw, greedy=True)
            for j, i in enumerate(b["ids"]):
                if int(pred[j].argmax()) != g["picks"][i][3]:
                    raise ValueError("different draft")
                n = len(menus[i][1])
                for z, col in ((pred, 5), (raw, 3)):
                    error = max(
                        error,
                        float(
                            np.abs(
                                (z[j, :n] * b["temp"][j]).numpy() - g["kg"][i][col]
                            ).max()
                        ),
                    )
    if error > 0.003:
        raise ValueError(f"logit error {error}")
    return {"n": len(meta), "max": error}


def report():
    import torch

    torch.set_num_threads(1)
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    cells, rows = {}, {}
    for k in ARMS:
        cells[k], rows[k] = evaluate(k, ref, (FOLDER / k, spec(k), EXTRA))
    paired = {
        key: differences(rows, heroes, pairs=[ARMS], panels=(EXTRA,))
        for key, heroes in [("all", ROLES), *((h, [h]) for h in ROLES)]
    }
    write(
        Path("results/graph19-mixer.json"),
        {
            "seal": digest(PATH / "lock.json"),
            "parity": {h: verify(h) for h in ROLES},
            "cells": cells,
            "paired": paired,
        },
    )
    evidence(
        arms=ARMS,
        panel=EXTRA,
        folder=FOLDER,
        switches=[ARMS],
        relation=spec,
        edition="19-mixer",
    )


if __name__ == "__main__":
    seal()
    if sys.argv[1] == "eval":
        report()
    else:
        with (
            patch.object(run, "ACTORS", MODELS),
            ThreadPoolExecutor(int(sys.argv[1])) as pool,
        ):
            list(pool.map(run.play, [("unmixed", h, s) for s in EXTRA for h in ROLES]))
