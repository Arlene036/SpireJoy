"""Audit the exact pairwise loss derivative in the fixed graph direction."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval
from g44_train import weights
from g45_train import bias
from g46_diagnose import preference
from g46_fixed import corrected
from g46_train import paired


def parts(z, g, w, skip=None):
    # Positive derivative means a local increase in the graph gain raises loss.
    # The centered correction penalty stays fixed under this intervention.
    margins = (z[:, None] - z[None, :]) / 2
    projection = (g[:, None] - g[None, :]) / 2
    terms = -w * projection * np.exp(-np.logaddexp(0.0, margins))
    n = max(np.count_nonzero(w), 1)
    result = [terms.sum(), terms[terms < 0].sum(), terms[terms > 0].sum()]
    if skip is not None:
        mask = skip[:, None] | skip[None, :]
        result += [terms[mask].sum(), terms[~mask].sum()]
    return np.array(result) / n


def audit(rows, k, repeated):
    pred = corrected(rows, "swap" if k == "new" else "original")
    by = {}
    for r, p in zip(rows, pred, strict=True):
        w = weights(preference(r, k, repeated))
        g = bias(r).astype(float)
        parent = r["baseline"].astype(float)
        for tag, z in [
            ("equal", np.zeros_like(p)),
            ("parent_without_bias", parent - g),
            ("parent", parent),
            ("trained", p),
        ]:
            by.setdefault(tag, []).append(parts(z, g, w, r["cls_kind"] == 18))
    return {
        name: {
            "with_skip": interval(np.array(x)[:, 3]),
            "without_skip": interval(np.array(x)[:, 4]),
            "derivative": interval(np.array(x)[:, 0]),
            "aligned": float(np.mean(np.array(x)[:, 1])),
            "opposed": float(np.mean(np.array(x)[:, 2])),
        }
        for name, x in by.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = {}
    for tag in ("train", "panel"):
        rows, _ = paired(tag)
        out[tag] = {
            h: {
                k: audit([r for r in rows if r["hero"] == h], k, tag == "panel")
                for k in ("old", "new")
            }
            for h in HEROES
        }
    Path("results/graph46-gradient.json").write_text(encode(out) + "\n")
