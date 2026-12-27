"""After-test decomposition of the rare-menu diagnostic. Same controls, no actor edits."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g52_audit import ci
from g53_audit import infer
from g57_context import soft
from g62_panel import rows
from g63_audit import model
from v8_collect import digest

KEYS = ("base", "short", "wide", "long", "full")


def breakdown(data, models, ref):
    scores = {k: infer(net, data, "base") for k, net in models.items()}
    values = []
    for i, r in enumerate(data):
        card = r["cls_kind"] == 17
        skip = r["cls_kind"] == 18
        if not (card | skip).all():
            raise ValueError("unknown option")
        q = r["returns"][:, :, :2].mean(axis=2)
        pos = (q > q.mean(axis=1, keepdims=True) + 1e-8).all(axis=0)
        p = np.array([soft(scores[k][i].astype(float)) for k in KEYS])
        rare = p[0] < 0.01
        mask = rare & pos
        if mask.any():
            values.append(
                [
                    mask.sum(),
                    (mask & card).sum(),
                    (mask & skip).sum(),
                    p[:, mask & card].sum(axis=1),
                    p[:, mask & skip].sum(axis=1),
                ]
            )
    if len(values) != ref["eligible"]:
        raise ValueError("different menu set")
    cards = np.array([x[3] for x in values])
    skips = np.array([x[4] for x in values])
    np.testing.assert_allclose(
        (cards + skips).mean(0), [ref["mass"][k][0] for k in KEYS], atol=1e-6
    )
    return {
        "menus": len(values),
        "cards": int(sum(x[1] for x in values)),
        "skips": int(sum(x[2] for x in values)),
        **{
            name: {
                **{k: float(x.mean()) for k, x in zip(KEYS, a.T, strict=True)},
                "full-long": ci(a[:, 4] - a[:, 3]),
                "wide-short": ci(a[:, 2] - a[:, 1]),
            }
            for name, a in (("take", cards), ("pass", skips))
        },
    }


def main():
    torch.set_num_threads(1)
    ref = Path("results/graph63-audit.json")
    audit = json.loads(ref.read_text())
    test = [r for r in rows("hold") if r["kind"] == "draft"]
    models = {k: model(k) for k in KEYS}
    out = {"audit": digest(ref), "code": digest(Path(__file__))}
    for h in HEROES:
        out[h] = breakdown(
            [r for r in test if r["hero"] == h], models, audit[h]["draft"]["rare"]
        )
        print(h, out[h]["take"], out[h]["pass"])
    Path("results/graph63-breakdown.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
