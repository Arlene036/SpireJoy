"""Post hoc, held-out ranking test only. No gradient updates or changes to any actor."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import g138_train as train
from g26_eval import encode
from g27_graph import COEFS
from g76_train import read_net
from g134_diagnostics import aggregate
from g134_target import CAP, target
from v8_collect import digest


def rank_controls(values, p, cards, scale):
    """Match the take mass. Use one feasible scale for every cyclic permutation."""
    ids = np.flatnonzero(cards)
    if len(ids) < 2 or len(values) != 2 or p[ids].sum() <= 0:
        raise ValueError("need a legal multi-card menu and two training streams")
    p = p / p.sum()
    adjusted = []
    for offset in range(len(ids)):
        a = values.copy()
        a[:, ids] = values[:, np.roll(ids, offset)]
        # One observation per half. No selection using the test streams.
        q = target(a.repeat(2, axis=0), p, scale)
        x = p.copy()
        x[ids] = q[ids] * p[ids].sum() / q[ids].sum()
        adjusted.append(x)
    raw = np.stack(adjusted)
    delta = raw - raw.mean(0)
    delta[:, ~cards] = 0
    limit = np.maximum(0.0, -delta.min(0))
    eligible = limit > 0
    shrink = min(
        1.0,
        CAP / max(0.5 * np.abs(delta).sum(1).max(), 1.0e-12),
        float(np.min(p[eligible] / limit[eligible], initial=1.0)),
    )
    centered = p + shrink * delta
    if (
        centered.min() < -1.0e-9
        or not np.allclose(centered.mean(0), p, atol=1e-10)
        or not np.allclose(centered.sum(1), 1.0)
        or not np.allclose(centered[:, ~cards], p[~cards])
    ):
        raise ValueError("invalid rank intervention")
    return raw, centered, shrink


def compare(t, scale):
    p = t["p"]
    p = p / p.sum()
    cards = t["case"][2].eq(17).numpy()
    fixed = t["case"][3].numpy() @ COEFS["strong"]
    if cards.sum() < 2 or np.ptp(fixed[cards]) < 1.0e-6:
        return None
    y = t["full"]
    measurements = defaultdict(list)
    for a, b in [(slice(0, 2), slice(2, 4)), (slice(2, 4), slice(0, 2))]:
        x, z, shrink = rank_controls(y[a], p, cards, scale)
        measurements["scale"].append(shrink)
        measurements["null_shift"].append(float((x.mean(0) - p) @ fixed))
        measurements["null_residual"].append(float((z.mean(0) - p) @ fixed))
        for key, change in (
            ("old", x[0] - p),
            ("center", z[0] - p),
            ("diff", z[0] - x[0]),
        ):
            measurements[key + "_tv"].append(float(0.5 * np.abs(change).sum()))
            measurements[key + "_fit"].append(float(y[a].mean(0) @ change))
            for m in ("full", "quality", "clear"):
                measurements[key + "_" + m].append(float(t[m][b].mean(0) @ change))
    return {k: float(np.mean(v)) for k, v in measurements.items()}


def main():
    torch.set_num_threads(1)
    d = json.loads(train.OUT.read_text())
    if d["inputs"] != train.origin():
        raise ValueError("wrong start")
    rows, _ = train.load("hold", read_net(train.START).requires_grad_(False))
    cases = defaultdict(list)
    for t in rows:
        if t["role"] != "draft" or t["tag"] != "ordinary":
            continue
        x = compare(t, d["scale"]["draft"])
        if x:
            cases[t["hero"]].append((t["opening"], x))
    paths = [
        Path("g138_center.py"),
        train.OUT,
        train.bank.mark("hold"),
        Path("g134_target.py"),
        Path("g129_objective.py"),
    ]
    out = {
        "source": {str(s): digest(s) for s in paths},
        "heroes": {k: aggregate(v) for k, v in cases.items()},
    }
    for k, x in out["heroes"].items():
        print(k, x["menus"], x["stats"]["diff_full"])
    Path("results/graph138-center.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
