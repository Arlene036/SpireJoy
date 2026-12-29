"""Toggle graph strength in-place on natural Full draft states. Evaluation only."""

from collections import Counter
from statistics import fmean

import numpy as np

from g27_graph import COEFS
from g57_context import soft

LEVELS = (0, 1, 4)


def project(z, edges, take, scale):
    p = soft(np.asarray(z))
    if take.any():
        v = np.asarray(z) + scale * (np.asarray(edges) @ COEFS["strong"])
        p[take] = p[take].sum() * soft(v[take] / 0.35)
    return p


def measure(rows, names, vocab):
    sample = {k: [] for k in names}
    counts = Counter()
    error = 0.0
    for r in rows:
        for (_, _, options, _, at), (j, _, _, z, x, actual) in zip(
            r["picks"], r["context57"], strict=True
        ):
            if j != at or len(z) != len(options):
                raise ValueError("misaligned draft")
            take = np.asarray([k == 17 for k, _ in options])
            p = np.stack([project(z, x, take, k) for k in LEVELS])
            error = max(error, float(np.max(abs(p[1] - soft(np.asarray(actual))))))
            if error > 3e-6:
                raise ValueError(("wrong policy", error))
            counts.update(
                menus=1,
                changed=int(p[0].argmax() != p[1].argmax()),
                stronger=int(p[1].argmax() != p[2].argmax()),
            )
            cards = np.array(
                [
                    vocab[i][1].removesuffix("_CARD") if k == 17 else ""
                    for k, i in options
                ]
            )
            for name in set(cards) & sample.keys():
                sample[name].append(p[:, cards == name].sum(1))
    out = {}
    for k, v in sample.items():
        out[k] = {
            "menus": len(v),
            "mass": [fmean(vals) for vals in zip(*v, strict=True)] if v else None,
        }
    return {"counts": counts, "max_error": error, "levels": list(LEVELS), "cards": out}
