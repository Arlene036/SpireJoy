"""Post-hoc feature ablation in the draft critic only. No policy retraining."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g61_audit import model
from g61_bank import BASE, rows
from g61_value import center, features, ridge, utility
from v8_collect import digest


def without_graph(xs, data):
    out = []
    for x, r in zip(xs, data, strict=True):
        expected = center(np.tanh(r["edge"].astype(float)))
        if expected.shape[1] != 10 or not np.allclose(x[:, -10:], expected):
            raise ValueError("wrong graph feature indices")
        out.append(x[:, :-10])
    return out


def changes(data, with_graph, stripped):
    delta = []
    for r, p, q in zip(data, with_graph, stripped, strict=True):
        y = utility(r).mean(0)
        best = p == max(p)
        alt = q == max(q)
        delta.append(
            [
                float(np.any(best != alt)),
                y[best].mean() - y[alt].mean(),
                ((p - center(y)) ** 2).mean() - ((q - center(y)) ** 2).mean(),
                np.std(p - q),
            ]
        )
    flip, gap, mse, spread = np.array(delta).T
    return {
        "n": len(data),
        "changed": int(flip.sum()),
        "gain": ci(gap),
        "mse_change": ci(mse),
        "score_spread": ci(spread),
    }


def main():
    torch.set_num_threads(1)
    p = json.loads(Path("results/graph61-critic.json").read_text())
    if p["targets"] != digest(BASE / "targets.npz") or any(
        p[k] != digest(BASE / k / "complete.json") for k in ("fit", "hold")
    ):
        raise ValueError("wrong data")
    net = model("base")
    train = [r for r in rows("fit") if r["kind"] == "draft"]
    raw = list(features(net, train))
    w0 = ridge(train, without_graph(raw, train))
    w = ridge(train, raw)
    with np.load(BASE / "targets.npz") as z:
        if not np.allclose(w, z["draft_weights"]):
            raise ValueError("failed to reproduce frozen critic")
    out = {
        "source": digest(Path(__file__)),
        "fit": p["fit"],
        "hold": p["hold"],
        "input_widths": [len(w), len(w0)],
    }
    held = list(rows("hold"))
    for hero in HEROES:
        out[hero] = {}
        for kind in ("draft", "late"):
            rs = [r for r in held if r["hero"] == hero and r["kind"] == kind]
            x = list(features(net, rs))
            a = [v @ w for v in x]
            b = [v @ w0 for v in without_graph(x, rs)]
            out[hero][kind] = changes(rs, a, b)
            print(
                hero,
                kind,
                out[hero][kind]["changed"],
                out[hero][kind]["gain"],
                flush=True,
            )
    Path("results/graph61-ablation.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
