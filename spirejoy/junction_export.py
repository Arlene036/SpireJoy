"""Audit the exported draft logits and account for the comparison loss by pair."""

import json
from itertools import islice

import numpy as np

from junction_collect import ROOT
from junction_data import load
from junction_diagnostics import forecast
from junction_fit import LABELS, validate
from junction_loss import batch, relative_bce
from relay_cache import model_for, paths
from v9_data import decode


def breakdown(base, current, targets, legal):
    """Disjoint classes. The challenger contrast is a separate statistic.

    A favorable average target against every option need not coincide with a
    favorable head-to-head target against the starting policy's top option.
    """
    from collections import defaultdict

    rows = defaultdict(list)
    count = 0
    for z, x, p, ok in zip(base, current, targets, legal, strict=True):
        n = int(ok.sum())
        chosen = int(z[:n].argmax())
        count += int(chosen != x[:n].argmax())
        for i, j in zip(*np.triu_indices(n, 1), strict=True):
            diff = float(x[i] - z[i]) - float(x[j] - z[j])
            prob = float(p[i, j])
            if chosen not in (i, j):
                k = "others"
            else:
                if chosen == j:
                    diff = -diff
                    prob = 1 - prob
                if abs(prob - 0.5) < 1e-7:
                    k = "tie"
                else:
                    k = "favorite" if prob > 0.5 else "alternative"
            bce = float(np.logaddexp(0, diff) - prob * diff)
            rows[k].append((bce, diff, prob))
    groups = {}
    for k, v in rows.items():
        a, b, c = np.asarray(v).T
        groups[k] = {
            "pairs": len(v),
            "loss": float(a.mean()),
            "sum_improvement": float((np.log(2) - a).sum()),
            "aligned": int(((c - 0.5) * b > 0).sum()),
            "positive": int((b > 0).sum()),
            "mean_change": float(b.mean()),
        }
    return {"groups": groups, "changed": count}


def stretch(base, current, legal):
    """Least-squares global rescaling after removing per-menu constants."""

    def center(x):
        mean = np.where(legal, x, 0.0).sum(axis=1, keepdims=True) / legal.sum(
            axis=1, keepdims=True
        )
        return (x - mean)[legal].astype(float)

    x = center(base)
    d = center(current) - x
    if x @ x <= 1e-16 or d @ d <= 1e-16:
        return {"scale": 1.0, "share": 0.0}
    slope = (x @ d) / (x @ x)
    return {"scale": float(1 + slope), "share": float((x @ d) ** 2 / (x @ x) / (d @ d))}


def audit():
    import torch

    from loom_net import forward

    torch.set_num_threads(2)
    inputs = []
    for m in load():
        role, s = m["key"].split("-")
        logs, _ = paths("binary", role, int(s))
        inputs.append(next(islice(decode(logs[1]), m["idx"], None)))
    predictions = forecast(inputs, ["parent", *LABELS])
    b, y = batch()
    z0 = b["z"]

    def padded(tag):
        v = z0.clone()
        for i, a in enumerate(predictions[tag]):
            if len(a) != int(b["legal"][i].sum()):
                raise ValueError("misaligned exports")
            v[i, : len(a)] = torch.tensor(a) / 2.5
        return v

    error = float(abs(padded("parent") - z0).max())
    if error > 0.003:
        raise ValueError("changed parent")
    out = {"reference_error": error}
    for j, k in enumerate(LABELS):
        meta = validate(k)
        model = model_for("binary")
        model.load_state_dict(
            torch.load(ROOT / k / "joint.pt", weights_only=True)["model"]
        )
        with torch.inference_mode():
            raw = forward(model, b)[0]
        z = padded(k)
        err = float(abs(z - raw).max())
        loss = float(relative_bce(z - z0, b["legal"], y[:, j]))
        if err > 0.003 or abs(loss - meta["final"]["comparison"]) > 1e-5:
            raise ValueError("disagreement between exported and trained policy")
        parts = breakdown(z0.numpy(), z.numpy(), y[:, j].numpy(), b["legal"].numpy())
        parts["stretch"] = stretch(z0.numpy(), z.numpy(), b["legal"].numpy())
        out[k] = {"actor": meta["actors"][-1], "error": err, "loss": loss, **parts}
    from junction_switch import inputs as screening_paths

    screens = [x[-1] for x in screening_paths()]
    reference = forecast(screens, ["parent", *LABELS])
    width = max(len(z) for z in reference["parent"])
    valid = np.array([[j < len(z) for j in range(width)] for z in reference["parent"]])

    def aligned(tag):
        return np.array([list(z) + [0.0] * (width - len(z)) for z in reference[tag]])

    for tag in LABELS:
        out[tag]["development"] = {
            "menus": len(screens),
            "changed": sum(
                int(np.argmax(x) != np.argmax(y))
                for x, y in zip(reference["parent"], reference[tag], strict=True)
            ),
            **stretch(aligned("parent"), aligned(tag), valid),
        }
    return out


if __name__ == "__main__":
    stats = audit()
    (ROOT / "exports.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(stats)
