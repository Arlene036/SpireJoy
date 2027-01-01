"""Estimate value of changing one draft decision, then reverting to parent."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g76_train import read_net
from g120_train import per_stream, replay
from g123_bank import BASE, FIELDS, rows
from g123_play import ARMS, folder
from v8_collect import digest

OUT = Path("results/graph123-transfer.json")


def leave_one_out(values):
    """Score the best action according to the other trajectories. Average ties."""
    if values.ndim != 2 or min(values.shape) < 2 or not np.isfinite(values).all():
        raise ValueError("need a full matched menu")
    others = values.sum(axis=0) - values
    winners = np.isclose(others, others.max(axis=1, keepdims=True), atol=1e-10, rtol=0)
    return float(((values * winners).sum(axis=1) / winners.sum(axis=1)).mean())


def describe(rows, old, new):
    deltas = {
        k: []
        for k in (
            "score",
            "now",
            "three",
            "stage",
            "J",
            "return",
            "won",
            "links",
            "flow",
            "reuse",
            "peak",
            "held_select",
            "oracle",
            "flip",
            "tv",
            "changed_1pp",
        )
    }
    for r, p, q in zip(rows, old, new, strict=True):
        y = per_stream(r["results"])
        diff = q - p
        if abs(diff.sum()) > 1e-5:
            raise ValueError("incomplete distribution")
        for key in (
            "now",
            "three",
            "stage",
            "J",
            "return",
            "won",
            "links",
            "flow",
            "reuse",
            "peak",
        ):
            deltas[key].append(
                float(r["results"][:, :, FIELDS.index(key)].mean(0) @ diff)
            )
        deltas["score"].append(float(y.mean(0) @ diff))
        deltas["held_select"].append(leave_one_out(y) - float(y.mean(0) @ p))
        deltas["oracle"].append(float(y.mean(0).max() - y.mean(0) @ p))
        deltas["flip"].append(float(p.argmax() != q.argmax()))
        deltas["tv"].append(float(abs(diff).sum() / 2))
        deltas["changed_1pp"].append(float(abs(diff).max() >= 0.01))
    n = sum(int(r["n_classes"]) for r in rows)
    return {
        "menus": len(rows),
        "options": n,
        "branches": sum(r["results"].shape[0] * r["results"].shape[1] for r in rows),
        "changes": {k: paired(v) for k, v in deltas.items()},
    }


@torch.no_grad()
def report():
    torch.set_num_threads(1)
    out = {"code": digest(Path(__file__))}
    a, b = [read_net(folder(ARMS[tag])) for tag in ("parent", "joint")]
    for part in ("train", "hold"):
        data = list(rows(part))
        out[part] = {"data": digest(BASE / part / "complete.json")}
        keys = set()
        for h in HEROES:
            sub = [r for r in data if r["hero"] == h]
            for r in sub:
                key = h, r["opening"]
                if key in keys:
                    raise ValueError("duplicate observation")
                keys.add(key)
            out[part][h] = describe(sub, replay(a, sub, True)[0], replay(b, sub)[0])
    return out


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
