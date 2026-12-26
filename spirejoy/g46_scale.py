"""Inference-only graph intervention. No actor or label updates here."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g45_train import bias
from g46_diagnose import preference
from g46_fixed import corrected, zero
from g46_train import paired


def sweep(row, full, empty):
    # Keep residual features fixed while changing the *explicit* bias.
    g = bias(row).astype(float)
    if np.ptp(g) <= 1e-6:
        return
    q = preference(row, "new", True).mean(0)
    joy = row["new"][4:, :, 1].mean(0)
    plays = prob(full)
    for name, z in (
        ("off", empty),
        ("no_bias", full - g),
        ("double", full + g),
        ("fourfold", full + 3 * g),
        ("bias_only", empty + g),
    ):
        d = prob(z) - plays
        yield (
            name,
            (
                int(z.argmax() != full.argmax()),
                d @ g,
                d @ q,
                d @ joy,
                d[row["cls_kind"] == 18].sum(),
            ),
        )


def audit(rows):
    by = {}
    for r, full, empty in zip(
        rows,
        corrected(rows, "swap"),
        corrected([zero(r) for r in rows], "swap"),
        strict=True,
    ):
        for key, v in sweep(r, full, empty):
            by.setdefault(key, []).append(v)
    return {
        key: {
            "n": len(x),
            "flips": sum(t[0] for t in x),
            **{
                m: interval([t[i] for t in x])
                for i, m in enumerate(("bias", "q", "joy", "skip"), 1)
            },
        }
        for key, x in by.items()
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, _ = paired("panel")
    out = {h: audit([r for r in rows if r["hero"] == h]) for h in HEROES}
    Path("results/graph46-scale.json").write_text(encode(out) + "\n")
