"""Offline controls for distinguishing contextual transfer from option priors."""

import numpy as np

from stride_events import AXES, N_TARGETS
from stride_forecast import design, metrics, solve


def inputs(model, panel):
    """Read only the candidate positions before the first attention layer."""
    import torch

    from v8_model import pack

    out = []
    for i in range(0, len(panel), 24):
        rows = [x[3] for x in panel[i : i + 24]]
        b = pack(rows)
        x = model.base.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
        for j, r in enumerate(rows):
            h = x[j, b.cls_pos[j, : r["n_classes"]]]
            out.append(h - h.mean(0))
    return torch.cat(out).double()


def before_attention(model, train, test, records):
    """Use the same observation weights and penalty convention as the context probe."""
    import torch

    if {p[0] for p in train} & {p[0] for p in test}:
        raise ValueError("opening leakage")
    with torch.no_grad():
        _, w, y = design(train)
        coef = solve(inputs(model, train), y, w)
        out = {}
        for role in sorted({p[1] for p in test}):
            part = [p for p in test if p[1] == role]
            _, w, y = design(part)
            pred = inputs(model, part) @ coef
            out[role] = metrics(pred, y, w)
            for row, forecast in zip(
                part, pred.split([len(z[4]) for z in part]), strict=True
            ):
                s, k, _, r, _ = row
                records[s, k, r["index"]]["pred"]["input"] = forecast.tolist()
    return out


def paired_error(rows, ref):
    """MSE difference with fixed per-act weights, resampling whole opening IDs."""
    ids = sorted({r["opening"] for r in rows})
    if len(ids) < 2:
        raise ValueError("too few openings")
    sums = np.zeros((len(ids), N_TARGETS + 1))
    counts = np.bincount([r["act"] for r in rows])
    for r in rows:
        truth = np.array(r["target"])

        delta = (truth - r["pred"]["stride"]) ** 2 - (truth - r["pred"][ref]) ** 2
        diff = np.mean(delta, axis=0)
        sums[ids.index(r["opening"])] += np.r_[diff, 1] / counts[r["act"]]
    samples = np.random.default_rng(96907).integers(len(ids), size=(5000, len(ids)))
    draws = sums[samples].sum(1)
    delta = sums.sum(0)
    return {
        k: {
            "mse_delta": float(delta[j] / delta[-1]),
            "ci": np.quantile(draws[:, j] / draws[:, -1], [0.025, 0.975]).tolist(),
        }
        for j, k in enumerate(AXES[:N_TARGETS])
    }
