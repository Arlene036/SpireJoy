"""How much can one legal option affect the centered surrogate at its old policy?"""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g53_audit import infer
from g57_context import soft
from g60_audit import model
from g60_bank import rows
from g60_play import stamp
from g60_policy import BASE
from v8_collect import digest


def sensitivity(z, temperature):
    """Derivative coefficient w.r.t. the unscaled score, before loss weighting."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("invalid temperature")
    p = soft(np.asarray(z, dtype=float) / temperature)
    return p, p * (1 - p) / temperature


def measure(data, scores, temperature):
    out = []
    for r, z in zip(data, scores, strict=True):
        card = r["cls_kind"] == 17
        skip = r["cls_kind"] == 18
        if not (skip.sum() == 1 and card.any() and (skip | card).all()):
            continue
        p, b = sensitivity(z, temperature)
        out.append(
            [p[skip][0], b[skip][0], np.min(p[card]), np.mean(p[card] < 0.001), p.max()]
        )
    x = np.array(out)
    return {
        "n": len(out),
        "skip_prob": x[:, 0].mean(),
        "skip_median": np.median(x[:, 0]),
        "skip_under_001": int((x[:, 0] < 0.001).sum()),
        "skip_coefficient": x[:, 1].mean(),
        "any_card_under_001": int((x[:, 2] < 0.001).sum()),
        "card_share_under_001": x[:, 3].mean(),
        "top_prob": x[:, 4].mean(),
    }


def main():
    torch.set_num_threads(1)
    data = [r for r in rows("hold") if not r["is_combat"]]
    out = {
        "code": digest(Path(__file__)),
        "panel": digest(BASE / "hold/complete.json"),
        "actors": {},
    }
    for label, actor, T, mode in (
        ("base", "base", 1, "base"),
        ("full", "full", 1, "base"),
        ("off", "off", 1, "off"),
        ("draft", "draft", 3, "base"),
    ):
        net = model(actor)
        out["actors"][label] = stamp(actor)
        results = out[label] = {}
        scores = infer(net, data, mode)
        for h in HEROES:
            results[h] = {}
            for k in ("draft", "late"):
                ix = [
                    i for i, r in enumerate(data) if r["kind"] == k and r["hero"] == h
                ]
                results[h][k] = measure(
                    [data[i] for i in ix], [scores[i] for i in ix], T
                )
    Path("results/graph60-signal.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
