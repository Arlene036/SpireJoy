"""Small public-token policy. Only game schema, static content and graph data enter initialization."""

import json
import struct
from copy import deepcopy
from hashlib import sha256

import torch
from torch import nn

from v8_model import N, pack

CONFIG = N.NetConfig(
    dim=32, n_layers=2, n_heads=2, ffn=80, num_hidden=48, head_hidden=32
)
SEED = 261206


class Scratch(nn.Module):
    def __init__(self, seed=SEED):
        from ppo.e2e import content_prior

        super().__init__()
        self.base = N.E2ENet(CONFIG, seed=seed, filled=N.C.FILL_EVENTS)
        self.base.set_prior(content_prior.table())
        del self.base.value, self.base.priv_id_gain
        self.build = deepcopy(self.base.blocks[-1])
        self.norm = deepcopy(self.base.norm)
        self.edges = nn.Parameter(torch.zeros(10))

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
            h = self.norm(self.build(x, attn))
            head = base.head_ooc
        option = h.gather(1, b.cls_pos[..., None].expand(-1, -1, h.shape[2]))
        return head(option, h[:, 0], base.kind(b.cls_kind)) + edge @ self.edges

    def export(self, folder):
        from ppo.e2e.export_wb import layout_header

        folder.mkdir(exist_ok=True, parents=True)
        out = {}
        for name in ("build", "combat"):
            weights = self.base.state_dict()
            if name == "build":
                for label, layer in (("blocks.1", self.build), ("norm", self.norm)):
                    weights.update(
                        {f"{label}.{k}": v for k, v in layer.state_dict().items()}
                    )
            data = bytearray()
            tensors = []
            for key, value in weights.items():
                tensors.append(
                    {"name": key, "shape": list(value.shape), "offset": len(data)}
                )
                data.extend(value.detach().cpu().numpy().astype("<f4").tobytes())
            header = {
                "format": "e2ew/1",
                "source": "scratch26",
                "source_sha256": sha256(data).hexdigest(),
                "net": CONFIG.to_dict(),
                "schema_sha256": N.C.schema_sha256(),
                "vocab_sha256": N.current_vocab_sha256(),
                "prior_sha256": self.base.prior_sha256,
                "game_version": "v0.111.0",
                "variant": name,
                "filled": list(N.C.FILL_EVENTS),
                "layout": layout_header(self.base),
                "tensors": tensors,
                "data_bytes": len(data),
            }
            h = json.dumps(header, sort_keys=True).encode()
            blob = struct.pack("<4sII", b"E2EW", 1, len(h)) + h + data
            (folder / (name + ".e2ew")).write_bytes(blob)
            out[name] = sha256(blob).hexdigest()
        rel = json.dumps({"coefficients": self.edges.detach().tolist()})
        (folder / "edges.json").write_text(rel)
        return {**out, "edges": sha256(rel.encode()).hexdigest()}


def batch(rows):
    b = pack(rows)
    edge = torch.zeros(*b.cls_pos.shape, 10)
    z = torch.full(b.cls_pos.shape, -1.0e7)
    mask = torch.zeros_like(z, dtype=torch.bool)
    for i, r in enumerate(rows):
        n = r["n_classes"]
        z[i, :n] = torch.as_tensor(r["logits"].copy())
        mask[i, :n] = True
        if "edge" in r:
            edge[i, :n] = torch.tensor(r["edge"])
    return b, edge, z, mask
