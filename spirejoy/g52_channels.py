"""Hold menus fixed. Separate the learned edge projection from the fixed prior."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g52_audit import ci, net
from g52_panel import PANEL, rows
from g52_train import logits, soft, valid
from v8_collect import digest


@torch.no_grad()
def compare(model, group, reference):
    b, e, _, mask = batch(group)
    prior = e @ reference
    empty = model(b, torch.zeros_like(e))
    full = model(b, e) + e @ (reference - model.edges)
    parts = {
        "off": empty,
        "fixed": empty + prior,
        "learned": full - prior,
        "full": full,
    }
    out = []
    for i, r in enumerate(group):
        n = r["n_classes"]
        if not np.any(np.ptp(r["edge"], axis=0) > 1e-7):
            continue
        kind = r["cls_kind"]
        card = kind == 17
        p = {
            k: soft(logits(z, mask, b.cls_kind, True)[i, :n].numpy().astype(float))
            for k, z in parts.items()
        }
        fixed = prior[i, :n].numpy()[card]
        learned = (full - prior - empty)[i, :n].numpy()[card]
        # Pairwise shifts in card logits. Drop ties in either path.
        pair = [
            float((u - v) / (x - y))
            for j, (x, u) in enumerate(zip(fixed, learned, strict=True))
            for y, v in zip(fixed[:j], learned[:j], strict=True)
            if abs(x - y) > 1e-5 and abs(u - v) > 1e-5
        ]
        q = r["returns"].sum(2).mean(0) * 0.5
        out.append((p, q, pair))
    return out


def summarize(values, key, ref):
    prob = [(p[key], p[ref], q) for p, q, _ in values]
    return {
        "different_top": sum(int(a.argmax() != b.argmax()) for a, b, _ in prob),
        "tv": np.mean([abs(a - b).sum() / 2 for a, b, _ in prob]),
        "paired_return": ci(np.asarray([(a - b) @ q for a, b, q in prob])),
    }


def main():
    torch.set_num_threads(1)
    panel = list(rows())
    result = {"panel": digest(PANEL / "complete.json")}
    reference = net("split").edges.detach()
    for key in ("split", "tuned", "equal", "internal"):
        model = net(key)
        result[key] = {}
        for h in HEROES:
            items = [r for r in panel if r["hero"] == h and valid(r["cls_kind"])]
            v = [
                x
                for i in range(0, len(items), 48)
                for x in compare(model, items[i : i + 48], reference)
            ]
            signs = [s for _, _, pairs in v for s in pairs]
            result[key][h] = {
                "menus": len(v),
                "non_ties": len(signs),
                "opposed": sum(r < 0 for r in signs),
                "median_ratio": float(np.median(signs)),
                **{
                    a + "-" + b: summarize(v, a, b)
                    for a, b in (
                        ("full", "off"),
                        ("learned", "off"),
                        ("fixed", "off"),
                        ("full", "learned"),
                        ("full", "fixed"),
                    )
                },
            }
            print(key, h, len(v), len(signs), sum(r < 0 for r in signs), flush=True)
    Path("results/graph52-channels.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
