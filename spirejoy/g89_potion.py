"""Exploratory intervention on potion probability at one held decision only."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import encode
from g65_panel import paired
from g81_gate import predict
from g83_train import read_net
from g88_fights import PANEL, ROOT
from g89_actions import FAMILIES
from g89_play import home
from v8_collect import digest


def replace_mass(p, q, mask):
    """Keep conditional rankings fixed for both sides of the partition."""
    if not mask.any() or mask.all():
        return p.copy()
    x = p.copy()
    for m in (mask, ~mask):
        if p[m].sum() <= 0 or not np.isfinite(q[m]).all():
            raise ValueError("unknown conditional policy")
        x[m] *= q[m].sum() / p[m].sum()
    return x


def trials():
    out = []
    info = json.loads(PANEL.read_text())
    for stages in info["heroes"].values():
        for z in stages.values():
            for r in z["valid"]:
                path = ROOT / r["file"]
                if digest(path) != r["hash"]:
                    raise ValueError("changed snapshot")
                with np.load(path, allow_pickle=False) as f:
                    obs = {k: v.item() if v.ndim == 0 else v for k, v in f.items()}
                y = obs.pop("returns")
                out.append((y, obs))
    return out


def measure(p, q, data):
    rows = []
    for a, b, (y, r) in zip(p, q, data, strict=True):
        mask = np.isin(r["cls_kind"], FAMILIES["potion"])
        if mask.all() or not mask.any():
            continue
        z = replace_mass(a, b, mask)
        reward = y.mean(0)
        clear = reward[:, 0]
        terminal = (reward[:, 1] + reward[:, -1]) / 2
        rows.append(
            [
                a[mask].sum(),
                b[mask].sum(),
                (a - b) @ clear,
                (z - a) @ clear,
                (z - a) @ terminal,
                (z - b) @ clear,
            ]
        )
    v = np.array(rows)
    names = (
        "full_p",
        "dense_p",
        "full_minus_dense",
        "delta_clear",
        "delta_terminal",
        "residual_clear",
    )
    return {
        "n": len(v),
        "measure": {k: paired(x) for k, x in zip(names, v.T, strict=True)},
    }


def run(steps=(96, 128)):
    torch.set_num_threads(1)
    data = trials()
    raw = [(y, dict(r, edge=np.zeros_like(r["edge"]))) for y, r in data]
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL),
        "roots": len(data),
        "by_step": {},
    }
    for step in steps:
        loc = {k: home(k) / f"step{step}" for k in ("full", "dense")}
        agents = [read_net(v) for v in loc.values()]
        cell = {"models": {k: digest(v / "scratch.pt") for k, v in loc.items()}}
        for key, context in (("assisted", data), ("raw", raw)):
            p, q = [predict(net, context) for net in agents]
            cell[key] = measure(p, q, data)
        out["by_step"][str(step)] = cell
    return out


if __name__ == "__main__":
    Path("results/graph89-potion.json").write_text(encode(run()) + "\n")
