"""Check the first and later actions on the diagnostic split after fitting."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g33_fixed import prob
from g48_fixed import summarize
from g50_check import changes, evaluate
from g50_followup import install
from g50_suffix import load


def compare(r, d):
    z = np.asarray(r["logits"], float)
    base = prob(z)
    now = prob(z + d)
    a = r["a"]
    return {
        "old": base[a],
        "new": now[a],
        "gain": now[a] - base[a],
        "top": float(now.argmax() == a),
        "top_old": float(z.argmax() == a),
        "tv": abs(now - base).sum() / 2,
        "not_top": float(now.argmax() != z.argmax()),
        "end": (now - base) @ (np.asarray(r["cls_kind"]) == 3),
    }


if __name__ == "__main__":
    install()
    torch.set_num_threads(1)
    out = {"verification": {k: evaluate(k) for k in ("first50", "mixed50")}}
    pairs = load("panel")
    for i, tag in enumerate(("first", "later")):
        rows = [r[i] for role in pairs for r in role]
        out[tag] = {}
        for key in ("sequence", "first", "mixed"):
            ds = changes(rows, key)
            out[tag][key] = summarize(
                [(r["case"], compare(r, d)) for r, d in zip(rows, ds, strict=True)]
            )
        print(tag, len(rows), flush=True)
    Path("results/graph50-position.json").write_text(encode(out) + "\n")
