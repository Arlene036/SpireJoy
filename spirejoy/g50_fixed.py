"""Two disjoint diagnostic panels. Never use the evaluation labels for fitting."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g33_fixed import prob
from g48_fixed import summarize
from g49_fixed import measure
from g49_train import read
from g50_check import changes
from g50_train import NAMES, supervise, trials


def align(r, p, old):
    s = np.asarray(r["trial"])
    top = s == s.max()
    end = np.asarray(r["cls_kind"]) == 3
    return {
        "tv": abs(p - old).sum() / 2,
        "flip": float(p.argmax() != old.argmax()),
        "old": old @ top,
        "new": p @ top,
        "change": (p - old) @ top,
        "first": float(top[p.argmax()]),
        "first_old": float(top[old.argmax()]),
        "margin": (p - old) @ supervise(r, "sequence"),
        "end": (p - old) @ end,
    }


def panel(rows, proposals):
    out = {}
    for part in NAMES:
        d = changes(rows, part)
        for amp in (1.0, 4.0) if part in ("sequence", "reach") else (1.0,):
            groups = defaultdict(list)
            for r, x in zip(rows, d, strict=True):
                z = np.asarray(r["logits"], float)
                old = prob(z)
                p = prob(z + amp * x)
                if proposals:
                    m = align(r, p, old)
                else:
                    m, rate = measure(r, p, old, "assisted")
                    if rate is not None:
                        groups["agreed"].append((r["case"], {"rate": rate}))
                for k in ("all", r["hero"]):
                    groups[k].append((r["case"], m))
            out[part + str(int(amp))] = {
                g: summarize(items) for g, items in groups.items()
            }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, _ = read("panel")
    data = {
        kind: panel([r for r in rows if r["dtype"] == t], False)
        for t, kind in [(1, "turn"), (10, "draft")]
    }
    data["trial"] = panel(trials("panel", 12), True)
    Path("results/graph50-fixed.json").write_text(encode(data) + "\n")
