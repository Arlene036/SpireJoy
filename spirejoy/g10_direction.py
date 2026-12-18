"""Isolate the antisymmetric component of the trained early path, leaving its mean fixed."""

from pathlib import Path

import numpy as np

from g6_probe import complete, conditional
from g7_probe import prepare, scores
from g9_collect import ROLES, ROOT, write
from g10_edges import adapt, bind
from g10_probe import model
from g10_run import ARMS, OUT
from g10_transfer import shift
from kg_monitor import contexts
from kg_panel import fixed

DEST = Path("results/graph10-direction.json")


def tilt(edge, power):
    x = edge.reshape(2, 2, -1)
    common = (x + x.flip(1)) * 0.5
    delta = (x - x.flip(1)) * 0.5
    return (common + power * delta).reshape_as(edge)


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
    batch = prepare(meta, menus, False)
    out = {}
    held = dict(np.load(OUT / "fixed.npz"))
    for key, gain in (("early", 16.0), ("strong", 32.0)):
        net, w, scale, _ = model(key)
        if not out:
            bind(net, batch[0], [r for r, _ in meta], menus)
        v = torch.load(
            ROOT / ARMS[key] / "joint.pt", map_location="cpu", weights_only=True
        )
        pred = {}
        for factor in [-1, 0, 1, 2, 4, 8]:
            edge = tilt(v["edge"], factor)

            def adapter(b, w, s, net=net, gate=v["gate"], edge=edge, gain=gain):
                return adapt(net, b, w, gate, s, edge, gain)

            pred[factor] = np.stack(scores(batch, net, w, scale, adapt=adapter))
        for p, k in [(1, key), (-1, "reverse" if key == "early" else "strongreverse")]:
            np.testing.assert_allclose(
                pred[p][: len(orig)], held[k], atol=1e-4, rtol=1e-5
            )
        eligible = np.concatenate(
            [
                b["neighbors"][:, 0].ne(b["neighbors"][:, 1]).any(-1).any(-1).numpy()
                for b in batch[0]
            ]
        )[np.argsort(batch[1])]
        out[key] = {}
        for h in ROLES:
            idx = ix[h]
            out[key][h] = {}
            for p, z in pred.items():
                stats = conditional(z, pairs[h])
                diff = shift(z - pred[0], pairs[h])
                changes = z[idx].argmax(1) != pred[0][idx].argmax(1)
                if (changes & ~eligible[idx]).any():
                    raise ValueError("symmetry broken")
                out[key][h][p] = {
                    **stats,
                    "eligible": int(eligible[idx].sum()),
                    "changes": int(changes.sum()),
                    "toward": int((diff > 1e-4).sum()),
                    "away": int((diff < -1e-4).sum()),
                }
        print(
            key,
            [
                (
                    p,
                    *[
                        sum(x[p][k] for x in out[key].values())
                        for k in ("changes", "toward", "away", "positive")
                    ],
                )
                for p in pred
            ],
            flush=True,
        )
    write(DEST, out)


if __name__ == "__main__":
    run()
