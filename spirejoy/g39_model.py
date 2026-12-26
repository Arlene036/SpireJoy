"""Project graph features into draft candidate tokens ahead of build self-attention."""

import json

import torch
from torch import nn

from g26_model import Scratch
from v8_collect import digest


class Context(Scratch):
    def __init__(self, enabled):
        super().__init__()
        self.edges.requires_grad_(False)
        self.link = nn.Parameter(torch.zeros(10, 32), requires_grad=enabled)

    def forward(self, b, edge):
        base = self.base
        x = base.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
        attn = (~b.pad)[:, None, None, :]
        x = base.blocks[0](x, attn)
        if b.is_combat.all():
            h = base.norm(base.blocks[1](x, attn))
            head = base.head_combat
        else:
            if b.is_combat.any():
                raise ValueError("mixed tower")
            if self.link.requires_grad or self.link.count_nonzero():
                x = x.scatter_add(
                    1, b.cls_pos[..., None].expand(-1, -1, 32), edge @ self.link
                )
            h = self.norm(self.build(x, attn))
            head = base.head_ooc
        option = h.gather(1, b.cls_pos[..., None].expand(-1, -1, h.shape[2]))
        return head(option, h[:, 0], base.kind(b.cls_kind)) + edge @ self.edges

    def export(self, folder):
        out = super().export(folder)
        if self.link.count_nonzero():
            p = folder / "edges.json"
            p.write_text(
                json.dumps(
                    dict(
                        json.loads(p.read_text()), context39=self.link.detach().tolist()
                    )
                )
            )
            out["edges"] = digest(p)
        return out
