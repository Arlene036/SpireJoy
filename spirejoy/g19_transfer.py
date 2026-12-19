"""Which score changes actually predict better continuations?

Training menus are reused, but payoffs are estimated on independent policy
streams. No g19 policy controls the suffix. Only the first decision varies.
"""

import json
from pathlib import Path

import numpy as np

from g6_run import graph
from g11_eval import wait_for
from g15_data import payment
from g15_model import signal
from g15_probe import choices, inputs
from g17_reliability import conflict
from g18_collect import OUT as DATA
from g18_collect import ROLES, WEIGHT, digest, read, write
from g19_audit import DIR, ret
from g19_run import ACTORS, relation
from joyrm.joy17 import Joy17RewardModel
from v9_data import decode

ARMS = ("standard", "scale", "reliable", "guide")


def batch():
    selection = DIR / "selection.json"
    targets = graph()["targets"]
    meta, menus, roots = [], [], []
    for _, h, s, [idx] in json.loads(selection.read_text())["tasks"]:
        path = DATA / "guide" / f"{h}-{s}.gz"
        g = read(path)[0]
        (p,) = [p for p in g["picks"] if p[-1] == idx]
        (row,) = [q for q in g["kg"] if q[0] == idx]
        _, deck, _, raw, x, z = row
        r = next(v for v in decode(path.with_suffix(".bin")) if v["index"] == idx)
        if r["a"] != p[3] or r["dtype"] != 10:
            raise ValueError("bad menu position")
        meta.append(({**r, "opts": p[2], "act": p[0]}, np.zeros_like(r["logits"])))
        menus.append((deck, p[2], p[0]))
        mapped = np.array([k == 17 and str(v) in targets for k, v in p[2]])
        u = signal(np.array(x))
        diff = conflict(np.array(raw), u, mapped)
        if diff is None or abs((np.subtract(z, raw) - WEIGHT * u) @ diff) > 1e-4:
            raise ValueError("mismatched direct prior")
        roots.append((h, s, idx, diff, np.array(raw)))
    return inputs(meta, menus), roots


def margins(pair, roots):
    values = {}
    for k in ARMS:
        spec = relation(k)
        pred = choices(pair, k, ["off", "full"], relation=spec, actors=ACTORS)
        learned = choices(
            pair, k, ["full"], relation={**spec, "lambda": 0.0}, actors=ACTORS
        )["full"]
        rows = []
        for (_, _, _, diff, raw), a, b, c in zip(
            roots, pred["off"], learned, pred["full"], strict=True
        ):
            rows.append(
                {
                    "base": float((a - raw) @ diff),
                    "learned": float((b - a) @ diff),
                    "direct": float((c - b) @ diff),
                    "full": float((c - raw) @ diff),
                    "unguided": int(a.argmax()),
                    "chosen": int(c.argmax()),
                }
            )
        values[k] = rows
    return values


def partition(payouts, diff):
    """Exact paired difference by outcome, averaging tied graph favorites per stream."""
    y, d = np.asarray(payouts), np.asarray(diff)
    if y.ndim != 2 or not y.shape[0] or d.shape != (y.shape[1],):
        raise ValueError("unpaired actions")
    weights = np.maximum(0, d)
    if (
        np.count_nonzero(d < 0) != 1
        or not np.isclose(d.sum(), 0)
        or not np.isclose(weights.sum(), 1)
    ):
        raise ValueError("expected one parent versus normalized alternatives")
    parent = y[:, [d.argmin()]]
    if not (np.isfinite(y) & (y >= 0) & (y <= 1)).all():
        raise ValueError("invalid Joy payout")
    masks = {
        "both": (parent > 0) & (y > 0),
        "graph_only": (parent == 0) & (y > 0),
        "parent_only": (parent > 0) & (y == 0),
        "neither": (parent == 0) & (y == 0),
    }
    return {
        name: [
            float((mask @ weights).mean()),
            float(((y - parent) * mask @ weights).mean()),
        ]
        for name, mask in masks.items()
    }


def allocation(rows):
    seeds, inv = np.unique([r["seed"] for r in rows], return_inverse=True)
    indices = np.random.default_rng(1931).integers(len(seeds), size=(5000, len(seeds)))
    counts = np.bincount(inv)[indices].sum(axis=1)
    result = {}
    parts = np.array([list(r["events"].values()) for r in rows])
    np.testing.assert_allclose(parts.sum(1)[:, 0], 1.0)
    np.testing.assert_allclose(parts.sum(1)[:, 1], [r["gain"] for r in rows], atol=1e-9)
    for j, name in enumerate(rows[0]["events"]):
        freq, effect = parts[:, j].T
        delta = np.bincount(inv, weights=effect)[indices].sum(axis=1) / counts
        result[name] = {
            "frequency": float(freq.mean()),
            "contribution": [
                float(effect.mean()),
                *np.quantile(delta, [0.025, 0.975]).tolist(),
            ],
        }
    return result


def observations(roots, pred):
    path = Path("results/graph19-retest.json")
    wait_for(path)
    if digest(DIR / "selection.json") != json.loads(path.read_text())["selection"]:
        raise ValueError("unverified retest")
    rm = Joy17RewardModel()
    rows = []
    for i, (h, s, idx, diff, raw) in enumerate(roots):
        _, factual, *lines = read(DIR / f"guide-{h}-{s}.gz")
        if factual["fork"][0] != idx or len(lines) != ret.N * len(diff):
            raise ValueError("missing option")
        for n, b in enumerate(lines):
            if b["fork"][2:4] != [1 + n // len(diff), n % len(diff)]:
                raise ValueError("unaligned retest")
        payouts = np.array([payment(b, rm)[2] for b in lines]).reshape(ret.N, len(diff))
        y = payouts.mean(0)
        gap = float(y @ diff)
        r = {
            "hero": h,
            "events": partition(payouts, diff),
            "seed": s,
            "gain": gap,
            "inherited": float(raw @ diff),
        }
        for k, values in pred.items():
            v = values[i]
            p, q = v["unguided"], v["chosen"]
            r[k] = {
                **v,
                "changed": int(p != q),
                "value": float(y[q]),
                "graph_effect": float(y[q] - y[p]),
            }
        rows.append(r)
    return rows


def summary(rows):
    # Resample by seed, keeping overlapping hero starts in the same cluster.
    seeds, inv = np.unique([r["seed"] for r in rows], return_inverse=True)
    boot = np.random.default_rng(1917).integers(len(seeds), size=(5000, len(seeds)))
    counts = np.bincount(inv)[boot].sum(1)

    def ci(x):
        draws = np.bincount(inv, weights=x)[boot].sum(1) / counts
        return [float(np.mean(x)), *np.quantile(draws, [0.025, 0.975]).tolist()]

    gain = np.array([r["gain"] for r in rows])
    out = {
        "n": len(rows),
        "better": int((gain > 1e-8).sum()),
        "worse": int((gain < -1e-8).sum()),
        "top_minus_parent": ci(gain),
    }
    for k in ARMS:
        chosen = np.array([r[k]["chosen"] for r in rows])
        z = {f: np.array([r[k][f] for r in rows]) for f in rows[0][k]}
        item = {
            "changed": int(z["changed"].sum()),
            "changed_vs_standard": int(
                (chosen != [r["standard"]["chosen"] for r in rows]).sum()
            ),
            "graph_effect": ci(z["graph_effect"]),
            "versus_standard": ci(z["value"] - [r["standard"]["value"] for r in rows]),
        }
        for head in ("base", "learned", "full"):
            v = z[head]
            # A positive product indicates that the change favors the higher-return side.
            item[head] = {
                "mean_shift": float(v.mean()),
                "toward": int((v > 1e-5).sum()),
                "same_direction": int(
                    ((np.abs(gain) > 1e-8) & (np.abs(v) > 1e-5) & (v * gain > 0)).sum()
                ),
                "directional_gain": ci(
                    np.sign(np.where(np.abs(v) > 1e-5, v, 0.0)) * gain
                ),
            }
        out[k] = item
    return out


def main():
    import torch

    torch.set_num_threads(2)
    pair, roots = batch()
    pred = margins(pair, roots)
    rows = observations(roots, pred)
    write(
        Path("results/graph19-split.json"),
        {
            h: allocation([r for r in rows if h == "all" or r["hero"] == h])
            for h in (*ROLES, "all")
        },
    )
    write(
        Path("results/graph19-transfer.json"),
        {
            h: summary([r for r in rows if h == "all" or r["hero"] == h])
            for h in (*ROLES, "all")
        },
    )


if __name__ == "__main__":
    main()
