"""Export the late-only intervention and compare unrounded model scores to Rust."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from g7_probe import network
from g7_view import page
from g9_collect import ROLES, ROOT, read, weights, write
from g12_model import predict
from g12_probe import inputs
from g13_late import ACTOR, KEY, relation
from g13_run import BIN, OUT, TEST
from kg_panel import fixed
from v9_data import decode


def scores(menu):
    import torch

    net, w = network(ACTOR)
    state = torch.load(ROOT / ACTOR / "joint.pt", map_location="cpu", weights_only=True)
    r = relation()
    return predict(
        menu,
        net,
        w,
        state["gate"],
        r["scale"],
        state["edge"],
        r["gain"],
        state["mixer"],
    )


def parity(h):
    folder = OUT / KEY
    a, b, d = weights(ACTOR)
    s = TEST[0]
    dst = folder / f"{h}-{s}.bin"
    g = json.loads(
        subprocess.check_output(
            [BIN, a, b, h, str(s), "panel", dst, "--draft", d],
            env=dict(os.environ, SPIRE_RELATION=str(folder / "relation.json")),
        )
    )
    ref = read(folder / f"{h}-{s}.gz")[0]
    meta, menus = [], []
    for r, x, y, z in zip(
        decode(dst), g["picks"], ref["picks"], ref["kg"], strict=True
    ):
        if x[:4] != y[:4] or y[3] != r["a"]:
            raise ValueError("different menu")
        meta.append((r, np.zeros_like(r["logits"])))
        menus.append((z[1], x[2], x[0]))
    errors = []
    for v, rec, p in zip(
        scores(inputs(meta, menus)), ref["kg"], ref["picks"], strict=True
    ):
        errors.append(float(abs(v - np.asarray(rec[-1])).max()))
        if v.argmax() != p[3] or errors[-1] > 0.003:
            raise ValueError("late projection differs from simulator")
    return {"n": len(errors), "error": max(errors)}


def main():
    import torch

    torch.set_num_threads(2)
    rows = list(fixed())
    pair = inputs(
        [(r, k) for _, _, _, r, _, k in rows],
        [(d, r["opts"], r["act"]) for _, _, _, r, d, _ in rows],
    )
    z = np.stack(scores(pair))
    np.savez_compressed(OUT / "extra.npz", late=z)
    page(OUT, "knowledge/compare13.html")
    write(Path("results/graph13-late-parity.json"), {h: parity(h) for h in ROLES})


if __name__ == "__main__":
    main()
