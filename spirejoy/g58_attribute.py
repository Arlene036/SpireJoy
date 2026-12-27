"""Split paired one-step effects into skip mass and conditional card ranking."""

from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g55_bank import FIELDS
from g57_context import soft
from g58_panel import PANEL, rows
from g58_play import ARMS
from v8_collect import digest


def split(skip, left, right, q):
    """Average the two replacement orders. The pieces sum exactly per menu."""
    if skip.sum() != 1 or skip.all():
        raise ValueError("need one legal skip and at least one card")
    p, r = soft(left), soft(right)
    x, y = p[skip].item(), r[skip].item()
    a, b = soft(left[~skip]) @ q[~skip], soft(right[~skip]) @ q[~skip]
    skip_part = (x - y) * (q[skip][0] - (a + b) * 0.5)
    card_part = (1 - (x + y) * 0.5) * (a - b)
    total = (p - r) @ q
    if not np.allclose(total, skip_part + card_part, atol=1e-9):
        raise ValueError("unmatched change")
    return [total, skip_part, card_part]


def main():
    import torch

    from g52_audit import ci
    from g53_audit import infer
    from g58_audit import read
    from g58_play import info

    torch.set_num_threads(1)
    items = list(rows())
    report = {
        "code": digest(Path(__file__)),
        "panel": digest(PANEL / "complete.json"),
        "models": {},
    }
    for h in HEROES:
        data = [
            r
            for r in items
            if r["hero"] == h
            and r["kind"] == "draft"
            and (r["cls_kind"] == 18).sum() == 1
            and (r["cls_kind"] == 17).any()
            and np.isin(r["cls_kind"], [17, 18]).all()
        ]
        sources = {}
        for k in ("full", "private", "flat", "off", "privateOff"):
            actor = ARMS[k]
            report["models"][k] = info(actor.arm)["tensors"][str(actor.step)]
            net = read(actor.arm, actor.step)
            sources[k] = [
                z.astype(float)
                for z in infer(net, data, "base" if actor.graph else "off")
            ]
        report[h] = {}
        for a, b in (
            ("full", "private"),
            ("full", "flat"),
            ("full", "off"),
            ("private", "privateOff"),
        ):
            vec = np.array(
                [
                    split(r["cls_kind"] == 18, l, z, r["returns"].mean(0))
                    for r, l, z in zip(data, sources[a], sources[b], strict=True)
                ]
            )
            report[h][a + "-" + b] = {
                "n": len(vec),
                **{
                    name: {field: ci(v) for field, v in zip(FIELDS, m.T, strict=True)}
                    for name, m in zip(
                        ("total", "skip_mass", "ranking"),
                        vec.transpose(1, 0, 2),
                        strict=True,
                    )
                },
            }
            print(h, a, b, len(vec), vec.mean(0)[:, 1])
    Path("results/graph58-attribute.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
