"""Inference and target audit for archived V3 models only."""

import torch
from torch import nn

from v2_env import ROOT, load
from v2_routes import OUT
from v2_signal import V, opt
from v3_data import D
from v3_eval import Player
from v3_joint import build


def teacher_rows():
    for f in sorted(OUT.glob("*-default.gz")):
        a = load(f)
        b = load(f.with_name(f.name.replace("-default", "-fork")))
        j = next(
            i
            for i, (p, q) in enumerate(zip(a["path"], b["path"], strict=False))
            if p["selected"] != q["selected"]
        )
        p = b["path"][j]
        key = V[opt(p, p["selected"])][1]
        seed = b["seed"]
        files = (
            [D / f"combat/{seed}-{key}.gz"]
            if b["role"] == "Ironclad"
            else [OUT / f"probe-{seed}-{arm}.gz" for arm in ("build", "play", "both")]
        )
        yield a, j, [[a], [b] + [load(g) for g in files]]
    for f in sorted((ROOT / "fork").glob("*.gz")):
        d = load(f)
        if d.get("siblings"):
            j = next(i for i, p in enumerate(d["path"]) if p.get("saved"))
            yield d, j, [[r] for r in [d, *d["siblings"]]]


def head():
    return nn.Sequential(nn.Linear(96, 32), nn.Tanh(), nn.Linear(32, 1, bias=False))


def embeddings(net, role, p):
    s, x = build(role, p)
    ctx = net.plan(torch.from_numpy(s)).expand(len(x), -1)
    card = net.card(torch.from_numpy(x))
    return torch.cat((ctx, card, ctx * card), -1)


def adjust(model, x):
    y = model(x).flatten()
    return y - y.mean()


class Distilled(Player):
    def __init__(self, weight=1.0):
        super().__init__(170, 0.14, 0.8)
        self.correction = head().eval()
        self.weight = weight

    @torch.no_grad()
    def draft(self, c, p, h, path):
        a = super().draft(c, p, h, path)
        if p["type"] != 10:
            return a
        x = embeddings(self.model, c, p)
        y = adjust(self.correction, x) * self.weight
        p["correction"] = y.tolist()
        scores = torch.tensor(p["new"]) + self.scale * torch.tensor(p["delta"]) + y
        return int(scores.argmax())
