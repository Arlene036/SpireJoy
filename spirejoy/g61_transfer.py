"""Hold continuation fixed and isolate the critic, policy target and fitted actor."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g53_audit import infer
from g57_context import soft
from g61_audit import model
from g61_aux import target
from g61_bank import BASE, rows
from g61_play import ARMS
from g61_policy import END, info
from g61_value import features, utility
from v8_collect import digest


def paired(y, p, b):
    gain, tv = [], []
    for a, u, v in zip(y, p, b, strict=True):
        gain.append((u - v) @ a)
        tv.append(abs(u - v).sum() / 2)
    return {"gain": ci(np.array(gain)), "tv": float(np.mean(tv))}


@torch.no_grad()
def measure(data, models, weights, active):
    cb = data[0]["is_combat"]
    base = models["base"]
    y = [utility(r).mean(0) for r in data]
    pred = [x @ weights for x in features(base, data)]
    bonus = [r["bonus"] if cb else r["edge"] @ base.edges.numpy() for r in data]
    scores = {k: infer(v, data, "off") for k, v in models.items()}
    for tag in ("plain", "corrected"):
        scores[tag] = [
            target(x, q, cb, active and tag == "corrected")
            for x, q in zip(scores["base"], pred, strict=True)
        ]
    p = {
        key: [soft(x.astype(float) + b) for x, b in zip(z, bonus, strict=True)]
        for key, z in scores.items()
    }
    p["critic"] = [(q == q.max()) / (q == q.max()).sum() for q in pred]
    p["uniform"] = [np.full(len(q), 1.0 / len(q)) for q in pred]
    matches = [
        ("critic", "uniform"),
        ("critic", "base"),
        ("plain", "base"),
        ("corrected", "plain"),
        ("corrected", "base"),
        ("flat", "ppo"),
        ("full", "flat"),
        ("full", "ppo"),
        ("full", "base"),
        ("full", "corrected"),
        ("flat", "plain"),
    ]
    report = {k + "-" + b: paired(y, p[k], p[b]) for k, b in matches}
    # Compare learned and requested changes in the raw relative logits.
    align, magnitude = [], []
    for i in range(len(data)):
        fitted = (scores["full"][i] - scores["flat"][i]).astype(float)
        fitted -= fitted.mean()
        requested = scores["corrected"][i] - scores["plain"][i]
        denom = requested @ requested
        if denom > 1e-10:
            align.append(float(fitted @ requested))
            magnitude.append(float(denom))
    return {
        "n": len(data),
        "paired": report,
        "nonzero": len(align),
        "positive": sum(v > 0 for v in align),
        "projection": sum(align) / sum(magnitude) if magnitude else None,
    }


def main():
    torch.set_num_threads(1)
    frozen = json.loads(Path("results/graph61-critic.json").read_text())
    if frozen["hold"] != digest(BASE / "hold/complete.json") or frozen[
        "targets"
    ] != digest(BASE / "targets.npz"):
        raise ValueError("critic or panel has changed")
    out = {
        "panel": frozen["hold"],
        "targets": frozen["targets"],
        "weights": {
            k: info(ARMS[k].arm)["tensors"][str(END)] for k in ("ppo", "flat", "full")
        },
        "code": digest(Path(__file__)),
    }
    models = {k: model(k) for k in ("base", "ppo", "flat", "full")}
    data = list(rows("hold"))
    with np.load(BASE / "targets.npz") as z:
        for h in HEROES:
            out[h] = {}
            for tag in ("draft", "late", "combat", "cb_late"):
                items = [r for r in data if r["hero"] == h and r["kind"] == tag]
                kind = "combat" if items[0]["is_combat"] else "draft"
                s = measure(
                    items, models, z[kind + "_weights"], frozen[kind]["enabled"]
                )
                if not np.allclose(
                    s["paired"]["critic-uniform"]["gain"], frozen[h][tag]["top"]
                ):
                    raise ValueError("incompatible estimates")
                out[h][tag] = s
                print(
                    h,
                    tag,
                    s["projection"],
                    s["paired"]["full-flat"]["gain"],
                    flush=True,
                )
    Path("results/graph61-transfer.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
