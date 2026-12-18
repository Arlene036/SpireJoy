"""Exploratory, frozen weights. Change early and late graph gains independently."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g4_probe import movement
from g6_probe import complete, conditional
from g7_probe import network
from g9_collect import ROLES, ROOT, write
from g12_model import predict
from g12_probe import inputs
from g12_support import gain, records
from g13_run import ARMS, OUT, config
from kg_monitor import contexts
from kg_panel import fixed

DOSES = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 1), (4, 1), (1, 2), (1, 4), (2, 2))


def scores(meta, menus):
    import torch

    pair = inputs(meta, menus)
    silent = ([{**b, "graph": torch.zeros_like(b["graph"])} for b in pair[0]], pair[1])
    result = {}
    for actor in ("paired", "amp"):
        net, w = network(ARMS[actor])
        r = config(actor)
        state = torch.load(
            ROOT / ARMS[actor] / "joint.pt", map_location="cpu", weights_only=True
        )
        for early, late in DOSES:
            # Setting the route scale to zero would suppress both paths. Instead
            # zero every summary field, which also disables the score mixer.
            values = predict(
                pair if late else silent,
                net,
                w,
                state["gate"],
                r["scale"] * (late or 1),
                state["edge"],
                r["gain"] * early,
                state["mixer"],
            )
            result[f"{actor}_{early}_{late}"] = np.stack(values)
    return result


def main():
    import torch

    torch.set_num_threads(2)
    src = list(fixed())
    meta, ix, pairs = contexts()
    raw = np.stack([x for _, x in meta])
    all_rows = complete(src, ix, pairs, raw)
    menus = [
        (entry[4], r["opts"], r["act"])
        for entry, (r, _) in zip(all_rows, meta, strict=True)
    ]
    z = scores(meta, menus)
    with np.load(OUT / "fixed.npz") as panel:
        for a, b in [
            ("paired_0_0", "off"),
            ("amp_0_0", "aoff"),
            ("paired_1_1", "paired"),
            ("amp_1_1", "amp"),
            ("paired_2_1", "up"),
            ("paired_2_2", "double"),
        ]:
            np.testing.assert_allclose(
                z[a][: len(src)], panel[b], atol=0.0001, rtol=0.00001
            )
    report = {}
    for h in ROLES:
        report[h] = {}
        for k, y in z.items():
            off = z[k.split("_")[0] + "_0_0"]
            report[h][k] = {
                "movement": movement(off[ix[h]], y[ix[h]], raw[ix[h]]),
                "response": conditional(y, pairs[h]),
                "held": Counter(),
            }
    hashes = {}
    data = list(records(hashes))
    if hashes != json.loads(Path("results/graph12-branches.json").read_text())["files"]:
        raise ValueError("inconsistent reserved streams")
    for n in sorted({len(r[3]) for r in data}):
        batch = [x for x in data if len(x[3]) == n]
        out = scores([(r, np.zeros(n)) for _, r, *_ in batch], [r[2] for r in batch])
        for j, (h, _, _, _, y) in enumerate(batch):
            for k, v in out.items():
                off = out[k.split("_")[0] + "_0_0"][j]
                a, b = int(v[j].argmax()), int(off.argmax())
                diff = float((y[4:, a, 1] - y[4:, b, 1]).mean())
                report[h][k]["held"].update(
                    roots=1, changed=int(a != b), delta=diff, **gain(y[4:], v[j])
                )
    write(Path("results/graph13-dose.json"), report)


if __name__ == "__main__":
    main()
