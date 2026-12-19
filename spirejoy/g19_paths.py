"""Factorial inference on frozen menus. Attribute reranking, not wins or reward."""

import itertools
import math
from pathlib import Path

import numpy as np

from g7_probe import network
from g15_model import prepare, project, signal
from g18_fit import ROOT, START
from g18_loss import Panel
from g18_origin import contrast
from g19_run import ACTORS, OUT, relation, write
from kg_panel import fixed

PARTS = ("messages", "features", "mixer", "prior")


def shapley(table):
    n = len(PARTS)
    if set(table) != set(range(1 << n)):
        raise ValueError("incomplete factorial panel")
    values = []
    for i in range(n):
        bit = 1 << i
        values.append(
            sum(
                (table[r | bit] - table[r]) / (n * math.comb(n - 1, r.bit_count()))
                for r in table
                if not r & bit
            )
        )
    np.testing.assert_allclose(sum(values), table[(1 << n) - 1] - table[0], atol=1.0e-5)
    return dict(zip(PARTS, values, strict=True))


def impact(start, end, diff):
    gaps = np.ptp((end - start)[:, :3], axis=1)
    return {
        "changed": int((start.argmax(1) != end.argmax(1)).sum()),
        "shifted": int((gaps > 1e-4).sum()),
        "quantile": np.quantile(gaps, [0.5, 0.95, 1.0]).tolist(),
        "margin": float(
            np.sum((end - start) * diff, axis=1)[np.any(diff, axis=1)].mean()
        ),
    }


def compute(k, panel):
    import torch

    from loom_net import forward

    spec = relation(k)
    net, w = network(ACTORS[k])
    starter = network(START)[0]
    ck = torch.load(
        ROOT / ACTORS[k] / "joint.pt", weights_only=True, map_location="cpu"
    )
    mats = {
        i: np.zeros((len(panel), 4))
        for i in [*range(16), "parent", "swap", "clock", "generic", "demand", "supply"]
    }
    with torch.no_grad():
        for b in panel.parts:
            raw = forward(net, b)[0]
            t = b["temp"][:, None]
            idx = b["ids"]
            mats["parent"][idx] = (forward(starter, b)[0] * t).numpy()
            for edges, features in itertools.product([0, 1], repeat=2):
                r = prepare(
                    net,
                    b,
                    w * features,
                    ck["gate"],
                    spec["scale"],
                    ck["edge"],
                    spec["gain"] * edges,
                    ck["mixer"],
                    spec["lambda"],
                )
                z = forward(net, r)[0]
                for mixer, prior in itertools.product([0, 1], repeat=2):
                    c = edges + 2 * features + 4 * mixer + 8 * prior
                    setting = {
                        **r,
                        "mixer": ck["mixer"] * mixer,
                        "lambda": spec["lambda"] * prior,
                    }
                    mats[c][idx] = (project(z, raw, setting, greedy=True) * t).numpy()
            for name, d in [("clock", {**b, "graph": b["reverse_order"]}), ("swap", b)]:
                r = prepare(
                    net,
                    d,
                    w,
                    ck["gate"],
                    spec["scale"],
                    ck["edge"],
                    spec["gain"],
                    ck["mixer"],
                    spec["lambda"],
                    reverse=name == "swap",
                )
                mats[name][idx] = (
                    project(forward(net, r)[0], raw, r, greedy=True) * t
                ).numpy()
            # Keep the connected mask but remove all ten fields and their centered copies.
            m = ck["mixer"].clone()
            m[:, :20] = 0
            g = prepare(net, b, w * 0, ck["gate"], spec["scale"], ck["edge"], 0, m, 0)
            mats["generic"][idx] = (project(raw, raw, g, greedy=True) * t).numpy()
            for name, cols in [("demand", (4, 5)), ("supply", (0, 2))]:
                x = b["graph"].clone()
                x[:, :, list(cols)] = 0
                # Prior only. No learned term can see the modified fields.
                mats[name][idx] = (
                    project(
                        raw,
                        raw,
                        {**g, "graph": x, "mixer": m * 0, "lambda": spec["lambda"]},
                        greedy=True,
                    )
                    * t
                ).numpy()
            np.testing.assert_allclose(
                (signal(b["graph"]) * spec["lambda"]).numpy(),
                panel.support[idx] * spec["lambda"],
                atol=1e-5,
            )
    return mats


def analyze(mats, panel, rows):
    mask = panel.mask[rows]
    u = panel.support[rows]
    vals = {k: v[rows] for k, v in mats.items()}
    diff = np.zeros_like(u)
    for i, (z, m, x) in enumerate(zip(vals["parent"], mask, u, strict=True)):
        _, pair = contrast(z, m, x)
        if pair:
            a, b, _ = pair
            diff[i, b] = 1
            diff[i, a] = -1
    n = int(np.count_nonzero(diff.any(1)))
    raw, y = vals[0], vals[15]
    table = {i: impact(raw, vals[i], diff) for i in range(16)}
    out = {
        "menus": len(rows),
        "disputed": n,
        "table": {str(i): r for i, r in table.items()},
    }
    for stat in ("changed", "margin"):
        out[stat] = shapley({i: r[stat] for i, r in table.items()})
    out["remove"] = {
        name: impact(vals[15 ^ (1 << i)], y, diff) for i, name in enumerate(PARTS)
    }
    out["other"] = {
        key: impact(raw, vals[key], diff) for key in ("generic", "demand", "supply")
    }
    out["perturb"] = {key: impact(vals[key], y, diff) for key in ("swap", "clock")}
    return out


def main():
    import torch

    torch.set_num_threads(1)
    panel = Panel()
    roles = np.array([h for h, *_ in fixed()])
    out = {}
    with np.load(OUT / "fixed.npz") as ref:
        for k, baseline in (("guide", "off"), ("standard", "standardOff")):
            vals = compute(k, panel)
            for i, name in [(0, baseline), (15, k)] + (
                [(7, "learned"), ("swap", "reversed"), ("clock", "chronology")]
                if k == "guide"
                else []
            ):
                np.testing.assert_allclose(vals[i], ref[name], atol=0.0001, rtol=0.0)
                np.testing.assert_array_equal(vals[i].argmax(1), ref[name].argmax(1))
            out[k] = {
                h: analyze(
                    vals,
                    panel,
                    np.arange(len(roles)) if h == "all" else np.flatnonzero(roles == h),
                )
                for h in ("Ironclad", "Silent", "all")
            }
    write(Path("results/graph19-paths.json"), out)


if __name__ == "__main__":
    main()
