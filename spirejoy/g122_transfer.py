"""Isolate a single action change on all held menus, then resume the reference policy."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

import g121_late as historical
import g122_plus as suite
from g26_eval import HEROES, encode
from g53_audit import infer
from g65_panel import paired
from g76_train import read_net
from g122_forks import FIELDS, MARK, read
from g122_gain import adjusted
from v8_collect import digest

OUT = Path("results/graph122-transfer.json")
ARMS = (
    "parent",
    "focus",
    "sequence",
    "combat_only",
    "varied",
    "bare",
    "warm",
    "historical",
)


def soft(z):
    v = np.exp(np.asarray(z, dtype=float) - max(z))
    return v / v.sum()


def row(z, scores, r, k):
    b = adjusted(
        scores,
        suite.gains(
            "combat_only"
            if k in ("bare", "warm")
            else "parent"
            if k == "historical"
            else k
        ),
    )
    u = (z + (0 if k == "bare" else b)) / (1 if k == "warm" else 0.30)
    if k == "historical" and not np.allclose(u, r["logits"], atol=0.0005, rtol=0):
        raise ValueError("failed to reproduce reference")
    return soft(u)


def measure(items):
    agg = {}
    for k in ARMS:
        xs = defaultdict(list)
        for group, prob, g in items:
            p, q = prob[k], prob["parent"]
            xs[group].append(
                (
                    (p - q) @ g,
                    0.5 * abs(p - q).sum(),
                    float(p.argmax() != q.argmax()),
                    float(max(p) >= 0.995),
                )
            )
        m = np.array([np.mean(z, axis=0) for z in xs.values()])
        agg[k] = {
            "delta": paired(m[:, 0]),
            "tv": fmean(m[:, 1]),
            "flips": fmean(m[:, 2]),
            "extreme": fmean(m[:, 3]),
        }
    return {"menus": len(items), "openings": len(xs), "stats": agg}


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    items = list(read())
    rows = [r for t, pos, r, s in items]
    vals = []
    params = {}
    for k in ARMS:
        mod = historical if k == "historical" else suite
        a = (
            "joint"
            if mod is historical
            else "combat_only"
            if k in ("warm", "bare")
            else k
        )
        folder = mod.folder(mod.ARMS[a])
        params[k] = digest(folder / "scratch.pt")
        vals.append(infer(read_net(folder), rows, "off"))
    groups = defaultdict(list)
    for (t, pos, r, s), zs in zip(items, zip(*vals, strict=True), strict=True):
        p = {k: row(z, s, r, k) for k, z in zip(ARMS, zs, strict=True)}
        g = r["results"][:, :, FIELDS.index("clear")].mean(axis=0)
        for stage in ("all", pos):
            groups[t["hero"], stage].append((t["opening"], p, g))
    return {
        "source": digest(Path(__file__)),
        "models": params,
        "menus": digest(MARK),
        "gains": suite.gains("combat_only"),
        "groups": {
            h: {k: measure(groups[h, k]) for k in ("all", "start", "middle", "last")}
            for h in HEROES
        },
    }


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
