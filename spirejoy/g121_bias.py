"""Sensitivity at the first Act 3 choice, freezing the continuation after it."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g121_bank import FIELDS, path, rows
from g121_extend import ROOT
from g121_fit import predict
from v8_collect import digest

OUT = Path("results/graph121-bias.json")


def distribution(z, t):
    a = np.exp((z - z.max()) / t)
    return a / a.sum()


def variants(z, offset, p):
    logits = z + offset
    d = {
        "standard": distribution(logits, 0.30),
        "warm": distribution(logits, 1.0),
        "bare": distribution(z, 0.3),
        "bare_warm": distribution(z, 1.0),
        "uniform": np.ones(len(z)) / len(z),
    }
    if not np.allclose(d["standard"], p, atol=1e-5):
        raise ValueError("bad offset")
    return d


def report():
    torch.set_num_threads(1)
    doc = {"code": digest(Path(__file__)), "selected": [], "held": {}}
    for part in ("late", "boss"):
        data = list(rows(part))
        ps, zs = predict("finals", data)
        for h in HEROES:
            estimates = []
            for r, p, z in zip(data, ps, zs, strict=True):
                if r["hero"] != h:
                    continue
                off = r["edge"][:, 0].astype(float)
                m = variants(z, off, p)
                y = r["results"][:, :, FIELDS.index("clear")].mean(0)
                if part == "boss":
                    estimates.append(
                        {k: float((q - p) @ y) for k, q in m.items()}
                        | {"clear": float(p @ y), "peak": float(p.max())}
                    )
                if not r["results"][:, :, FIELDS.index("won")].any():
                    continue
                extra = np.load(ROOT / (path(part, r, 1).stem + ".npy"))
                win = extra[:, :, FIELDS.index("won")].mean(0)
                record = {
                    "part": part,
                    "hero": h,
                    "menu": len(p),
                    "top_success": float(win[p.argmax()]),
                    "value": {k: float(q @ win) for k, q in m.items()},
                    "peak": float(p.max()),
                    "raw_gap": float(z.max() - z.min()),
                    "search_gap": float(off.max() - off.min()),
                }
                doc["selected"].append(record)
            if estimates:
                doc["held"][h] = {
                    "n": len(estimates),
                    "stats": {
                        k: paired([v[k] for v in estimates]) for k in estimates[0]
                    },
                }
    return doc


if __name__ == "__main__":
    d = report()
    OUT.write_text(encode(d) + "\n")
    for c in d["selected"]:
        print(c["hero"], c["menu"], {k: round(v, 6) for k, v in c["value"].items()})
