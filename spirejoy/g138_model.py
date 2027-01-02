"""Candidate graph input in the private build tower, independent of graph ranking."""

import json

import torch

from g26_eval import encode
from g76_train import read_net
from g128_train import logits


def inject(x, pos, edge, link):
    if link.shape != (10, 32) or edge.shape != (*pos.shape, 10):
        raise ValueError("graph dimensions")
    return x.scatter_add(1, pos[..., None].expand(-1, -1, 32), edge @ link)


def predict(net, link, x, pad, pos, kind, edge, combat):
    if not combat:
        x = inject(x, pos, edge, link)
    return logits(net, x, pad, pos, kind, edge, combat)


def write(folder, link, probes):
    p = folder / "edges.json"
    base = json.loads(p.read_text())
    if "context39" in base or "input138" in base:
        raise ValueError("duplicate projection")
    for name, scale in {"edges": 1, **probes}.items():
        params = (scale * link.detach()).tolist()
        (folder / (name + ".json")).write_text(encode(dict(base, input138=params)))


def read(folder, key="edges"):
    net = read_net(folder).requires_grad_(False)
    config = json.loads((folder / (key + ".json")).read_text())
    w = (
        torch.tensor(config["input138"])
        if "input138" in config
        else torch.zeros(10, 32)
    )
    if (
        w.shape != (10, 32)
        or not w.isfinite().all()
        or not torch.equal(torch.tensor(config["coefficients"]), net.edges)
    ):
        raise ValueError("bad policy graph")
    return net, w


class Actor:
    """Recompute deployed scores from uncached states, before rank projection."""

    def __init__(self, folder, key="edges"):
        self.net, self.link = read(folder, key)
        self.edges = self.net.edges

    def __call__(self, b, edge):
        net = self.net
        if (
            b.is_combat.all()
            or not (b.dtype == 10).any()
            or not self.link.count_nonzero()
        ):
            return net(b, edge)
        if b.is_combat.any():
            raise ValueError("mixed towers")
        base = net.base
        x = base.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
        mask = (~b.pad)[:, None, None, :]
        x = base.blocks[0](x, mask)
        x = inject(x, b.cls_pos, edge * (b.dtype == 10)[:, None, None], self.link)
        h = net.norm(net.build(x, mask))
        opt = h.gather(1, b.cls_pos[..., None].expand(-1, -1, 32))
        return base.head_ooc(opt, h[:, 0], base.kind(b.cls_kind)) + edge @ self.edges
