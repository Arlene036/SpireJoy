"""Separate changes in the marginal take rate from menu-specific selection.

Use only fresh retest outcomes, one independent opening per menu. All arms
share Full continuations. The estimand is a single policy substitution.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g75_gate import actor, panel, predict
from g75_panel import ROOT
from g75_play import BASE
from v8_collect import digest


def condition(data):
    """Expected gap to a propensity permutation within act and menu width."""
    buckets = defaultdict(list)
    for i, (key, p, marginal) in enumerate(data):
        buckets[key].append(i)
    p = np.array([x[1] for x in data])
    gain = np.stack([x[2] for x in data])
    if not np.isfinite(gain).all() or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("invalid probability or return")
    delta = p.copy()
    for rows in buckets.values():
        delta[rows] -= p[rows].mean()
    return delta, delta[:, None] * gain


def collect(h):
    menus = []
    values = []
    for r, x in panel(h):
        name = f"{h}-{r['opening']}.json"
        retest = json.loads((BASE / "retest" / name).read_text())
        if retest["lock"] != [digest(ROOT / name), digest(Path("g75_retest.py"))]:
            raise ValueError("different source")
        z = retest["result"]
        if z.get("cap"):
            continue
        menus.append((r, x))
        values.append(np.array(z["payoff"]))
    return menus, values


def evaluate(h):
    data, pay = collect(h)
    probabilities = {
        k: predict(actor(k), data)
        for k in ("full", "free", "bare", "win", "standard", "base", "off", "boost")
    }
    out = {}
    for k, column in probabilities.items():
        context = []
        for (r, _), p, y in zip(data, column, pay, strict=True):
            cards = np.array(r["take"])
            conditional = p[cards] / p[cards].sum()
            gap = y[~cards][0] - conditional @ y[cards]
            context.append(((r["act"], len(p)), p[~cards].item(), gap))
        delta, gains = condition(context)
        out[k] = {
            "n": len(data),
            "mean_skip": float(np.mean([x[1] for x in context])),
            "residual_sd": float(delta.std()),
            "vs_permutation": np.mean(gains, axis=0).tolist(),
        }
    contrasts = {}
    for a, b in [
        ("full", "free"),
        ("full", "base"),
        ("full", "off"),
        ("boost", "full"),
        ("off", "bare"),
        ("full", "standard"),
    ]:
        changes = []
        for p, q, y in zip(probabilities[a], probabilities[b], pay, strict=True):
            changes.append((p - q) @ y)
        contrasts[a + "-" + b] = [paired(x) for x in zip(*changes, strict=True)]
    return {"selectivity": out, "differences": contrasts}


def main():
    torch.set_num_threads(1)
    doc = {
        "panel": digest(Path("results/graph75-panel.json")),
        "retest": digest(Path("results/graph75-retest.json")),
        "code": digest(Path(__file__)),
        "heroes": {h: evaluate(h) for h in HEROES},
    }
    Path("results/graph75-select.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
