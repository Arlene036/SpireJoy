"""Change state and graph together. Compare relative shifts with both paths disabled."""

from pathlib import Path

import numpy as np

from g6_probe import complete, conditional
from g9_collect import ROLES, write
from g10_probe import predict
from g10_run import OUT
from kg_monitor import contexts
from kg_panel import fixed


def shift(z, pairs):
    a, b, u, v = np.asarray(pairs).T
    return (z[a, u] - z[a, v]) - (z[b, u] - z[b, v])


def run():
    import torch

    torch.set_num_threads(2)
    meta, ix, pairs = contexts()
    orig = list(fixed())
    rows = complete(orig, ix, pairs, np.stack([k for _, k in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    pred, _ = predict(meta, menus)
    with np.load(OUT / "fixed.npz") as held:
        for k, z in pred.items():
            np.testing.assert_allclose(z[: len(orig)], held[k], atol=0.0001, rtol=1e-5)
    report = {}
    for h in ROLES:
        report[h] = {}
        for k, z in pred.items():
            result = report[h][k] = {"visible": conditional(z, pairs[h])}
            for control in [
                "lateoff",
                "off",
                "strongoff",
                "cut",
                "strongcut",
                "reverse",
                "strongreverse",
                "early",
                "boost",
                "late",
            ]:
                delta = shift(z - pred[control], pairs[h])
                result[control] = {
                    "toward": int((delta > 1e-4).sum()),
                    "away": int((delta < -1e-4).sum()),
                    "mean": float(delta.mean()),
                }
        print(h, [(k, report[h][k]["visible"]["positive"]) for k in pred])
    write(Path("results/graph10-context.json"), report)


if __name__ == "__main__":
    run()
