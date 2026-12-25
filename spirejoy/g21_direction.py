"""How much of the measured draft gradient changes relative choices?

Analyze common spread, the ranking loss and fixed menu changes. No preference
is inserted into training. An equal win count may come from different streams.
"""

from pathlib import Path

import numpy as np

from g13_rank import objective
from g15_fit import ALPHA
from g15_model import signal
from g21_collect import BASE, OUT, ROLES, digest, write
from g21_credit import geometry
from g21_fit import readstate
from g21_gradient import gradients, linear_slope, matched
from g21_panels import load_panel
from g21_readout import LABELS, load, readout


def tangent(g, s):
    """Orthogonal component in parameter coordinates. Adam has a different metric."""
    g = g.double()
    s = s.double()
    return g - s * ((g * s).sum() / (s * s).sum())


def angular(g, s):
    part = tangent(g, s)
    return {
        "norm": float(g.norm()),
        "residual": float(part.norm()),
        "alignment": geometry(s, -g)["cosine"],
    }


def strata(w, j):
    """At two streams, nonzero mean win margin implies nonzero win rank weight."""
    a = w.get("rank_weight")
    b = j.get("rank_weight")
    if b is None:
        return {}
    if a is None:
        a = b * 0.0
    covered = j["mapped"]
    among = covered[:, :, None] & covered[:, None, :]
    return {
        "same_win_count": (a == 0) & (a.transpose(1, 2) == 0),
        "more_wins": a > 0,
        "fewer_wins": a.transpose(1, 2) > 0,
        "mapped_pair": among,
        "other_pair": ~among,
    }


def split_rank(win, joy, initial, normal, ref):
    import torch

    w = initial.clone().requires_grad_(True)
    parts = {}
    for left, right in zip(win, joy, strict=True):
        masks = strata(left, right)
        if not masks:
            continue
        raw, z = readout(right, w)
        for key, mask in masks.items():
            weights = right["rank_weight"] * mask
            stat = parts.setdefault(
                key,
                {"mass": 0.0, "count": 0, "menus": 0, "gradient": torch.zeros_like(w)},
            )
            if not weights.any():
                continue
            stat["mass"] += float(weights.sum())
            stat["count"] += int(weights.gt(0).sum())
            stat["menus"] += int(weights.gt(0).any(2).any(1).sum())
            loss = (
                ALPHA
                * 0.5
                * (
                    objective(raw, right["raw"], weights, True)
                    + objective(z, right["full"], weights, True)
                )
            )
            stat["gradient"] += torch.autograd.grad(loss, w, retain_graph=True)[
                0
            ].detach()
    for keys in [
        ("more_wins", "same_win_count", "fewer_wins"),
        ("mapped_pair", "other_pair"),
    ]:
        if abs(sum(parts[k]["mass"] for k in keys) - 1) > 1e-5:
            raise ValueError("misclassified rank")
        torch.testing.assert_close(
            sum(parts[k]["gradient"] for k in keys), ref, rtol=1e-4, atol=1e-6
        )
    for item in parts.values():
        g = item.pop("gradient")
        item.update(
            angular(g, normal), dot_share=float((g * ref).sum() / (ref * ref).sum())
        )
    return parts


def menu_pairs(z, panel):
    """Same 365 conflicts selected once, prior to training. Never reselect after fitting."""
    factors = np.zeros((len(panel["groups"]), 4))
    mapped = np.zeros_like(factors, dtype=bool)
    for b in panel["values"]:
        if b["mapped"].shape[1] != 4:
            raise ValueError("menu shape")
        factors[b["indices"]] = signal(b["graph"]).numpy()
        mapped[b["indices"]] = b["mapped"].numpy()
    raw = z["softOff"]
    old = raw.argmax(1)
    top = np.where(mapped, factors, -np.inf).max(1)
    best = np.where(mapped & (factors == top[:, None]), raw, -np.inf).argmax(1)
    rows = np.arange(len(raw))
    opposed = mapped[:, :3].all(1) & (old != 3) & (top > factors[rows, old] + 1e-5)
    return old, best, opposed


def movement(z, panel):
    old, best, opposed = menu_pairs(z, panel)
    result = {}
    heroes = np.array([h for h, _ in panel["groups"]])
    for h in ROLES:
        rows = np.flatnonzero(opposed & (heroes == h))
        a = old[rows]
        b = best[rows]

        def margin(k, rows=rows, a=a, b=b):
            return z[k][rows, b] - z[k][rows, a]

        result[h] = {"opposed": len(rows)}
        for suf in ("Off", ""):
            base = "soft" + suf
            for arm in ("w1", "first"):
                key = arm + suf
                shift = margin(key) - margin(base)
                result[h][key] = {
                    "narrowed": int(sum(shift > 1e-5)),
                    "widened": int(sum(shift < -1e-5)),
                    "median": float(np.median(shift)),
                    "mean": float(np.mean(shift)),
                    "base_best": int(sum(z[base][rows].argmax(1) == b)),
                    "now_best": int(sum(z[key][rows].argmax(1) == b)),
                    "skip": int(sum(z[key][rows].argmax(1) == 3)),
                }
            result[h]["comparison" + suf] = {
                "top_differences": int(
                    sum(
                        z["first" + suf][rows].argmax(1)
                        != z["w1" + suf][rows].argmax(1)
                    )
                ),
                "median_abs_gap_change": float(
                    np.median(abs(margin("first" + suf) - margin("w1" + suf)))
                ),
            }
    return result


def main():
    import torch

    torch.set_num_threads(1)
    initial = readstate(BASE)["model"]["draft_out.weight"].detach()
    a, b = [load(k) for k in LABELS]
    matched(a, b)
    s = linear_slope(a, initial)
    x, y = gradients(a, initial), gradients(b, initial)
    angular_data = {
        k: {
            "win": angular(x[k], s),
            "joy": angular(y[k], s),
            "tangent": geometry(tangent(x[k], s), tangent(y[k], s)),
        }
        for k in x
    }
    rank = split_rank(a, b, initial, s, y["rank"])
    path = OUT / "stage" / "fixed.npz"
    with np.load(path) as z:
        delta = movement(z, load_panel("fixed"))
    out = {
        "components": angular_data,
        "rank": rank,
        "conflicts": delta,
        "panel": digest(path),
        "input": digest(Path("results/graph21-gradients.json")),
    }
    write(Path("results/graph21-direction.json"), out)
    print("total", angular_data["total"])
    for k, v in rank.items():
        print(k, v["count"], round(v["mass"], 4), round(v["dot_share"], 4))
    for k, v in delta.items():
        print(k, v["opposed"], v["first"], v["firstOff"])


if __name__ == "__main__":
    main()
