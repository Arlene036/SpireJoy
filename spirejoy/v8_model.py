"""V8-B: share the public embedding and three blocks, split the last block."""

import json
import struct
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

from v8_collect import BASE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sts2-pycli/python"))
from ppo.e2e import net as N


def read_policy(path):
    raw = path.read_bytes()
    sig, ver, n = struct.unpack("<4sII", raw[:12])
    h = json.loads(raw[12 : 12 + n])
    if (sig, ver, h["schema_sha256"], h["vocab_sha256"]) != (
        b"E2EW",
        1,
        N.C.schema_sha256(),
        N.current_vocab_sha256(),
    ):
        raise ValueError("Incompatible public input schema")
    data = raw[12 + n :]
    if len(data) != h["data_bytes"] or h.get("part", "policy") != "policy":
        raise ValueError("Expected a complete E2EW policy")
    m = N.E2ENet(N.NetConfig.from_dict(h["net"]), filled=h["filled"], seed=8156)
    del m.value, m.priv_id_gain
    m.load_state_dict(
        {
            e["name"]: torch.from_numpy(
                np.frombuffer(data, "<f4", int(np.prod(e["shape"])), e["offset"])
                .copy()
                .reshape(e["shape"])
            )
            for e in h["tensors"]
        }
    )
    return m, h


class Joint(nn.Module):
    def __init__(self, path=BASE):
        super().__init__()
        self.base, self.header = read_policy(path)
        if len(self.base.blocks) != 4:
            raise ValueError("V8-B needs a four-block checkpoint")
        self.build_last = deepcopy(self.base.blocks[3])
        self.build_norm = deepcopy(self.base.norm)
        self.values = nn.ModuleList(
            nn.Sequential(nn.Linear(self.base.cfg.dim, 1), nn.Sigmoid())
            for _ in range(2)
        )

    def forward(self, b, combat):
        if not (b.is_combat == combat).all():
            raise ValueError("Microbatches must use the same tower")
        net = self.base
        x = net.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
        keep = (~b.pad)[:, None, None, :]
        for i in range(3):
            x = net.blocks[i](x, keep)
        last, norm, head = (
            (net.blocks[3], net.norm, net.head_combat)
            if combat
            else (self.build_last, self.build_norm, net.head_ooc)
        )
        h = norm(last(x, keep))
        state = h[:, 0]
        option = h.gather(1, b.cls_pos[..., None].expand(-1, -1, h.shape[-1]))
        kind = net.kind(b.cls_kind)
        logits = head(option, state, kind)
        if not combat and hasattr(self, "draft_out"):
            # Identical hidden projection to PolicyHead.forward. Only the
            # last 257 parameters differ on card-reward screens.
            z = torch.nn.functional.silu(
                head.opt(option) + head.kind(kind) + head.state(state)[:, None, :]
            )
            logits = torch.where(
                (b.dtype == 10).reshape(-1, 1),
                self.draft_out(z.float()).squeeze(-1),
                logits,
            )
        logits = logits.masked_fill(~b.opt_mask, -torch.inf)
        return logits, self.values[int(combat)](state).flatten(), state

    def export(self, path, combat, variant="v8b", *, draft=False):
        """Serialize a Rust-compatible view of either route. Shared weights are identical."""
        weights = self.base.state_dict()
        if draft:
            if combat or not hasattr(self, "draft_out"):
                raise ValueError("missing draft policy")
            weights.update(
                {"head_ooc.out." + k: v for k, v in self.draft_out.state_dict().items()}
            )
        if not combat:
            for name, layer in [
                ("blocks.3", self.build_last),
                ("norm", self.build_norm),
            ]:
                weights.update(
                    {name + "." + k: v for k, v in layer.state_dict().items()}
                )
        data = bytearray(self.header["data_bytes"])
        for e in self.header["tensors"]:
            payload = weights[e["name"]].cpu().numpy().astype("<f4").tobytes()
            data[e["offset"] : e["offset"] + len(payload)] = payload
        h = dict(
            self.header,
            source="local_simulation_policy",
            source_sha256=sha256(data).hexdigest(),
            variant=variant
            + ("-draft" if draft else "-combat" if combat else "-build"),
            from_state="allchar_v0111_policy",
        )
        hdr = json.dumps(h, sort_keys=True).encode()
        path.write_bytes(b"E2EW" + struct.pack("<II", 1, len(hdr)) + hdr + data)
        reloaded, _ = read_policy(path)
        if not all(
            torch.equal(v, weights[k]) for k, v in reloaded.state_dict().items()
        ):
            raise ValueError("Export changed policy weights")


def array(p):
    d = {
        k: np.asarray(p[k], dtype=dtype)
        for k, dtype in [
            ("cat", "i2"),
            ("sec", "u1"),
            ("cont", "u2"),
            ("tok_flags", "u1"),
            ("cls_tok", "u2"),
            ("cls_kind", "u1"),
            ("pool_tok", "u2"),
            ("pool_vid", "u2"),
            ("pool_w", "u2"),
        ]
    }
    d["cat"] = d["cat"].reshape(-1, 32)
    d["cont"] = d["cont"].view("<f2").reshape(-1, 210)
    d["pool_w"] = d["pool_w"].view("<f2")
    return dict(
        d,
        n_tok=len(d["sec"]),
        n_classes=len(d["cls_tok"]),
        n_pool=len(d["pool_tok"]),
        is_combat=p["is_combat"],
        dtype=p["dtype"],
        a=p["a"],
        logits=p["logits"],
        row=p["cb"],
    )


def pack(rows):
    d = {
        k: np.concatenate([r[k] for r in rows])
        for k in (
            "cat",
            "cont",
            "sec",
            "tok_flags",
            "cls_tok",
            "cls_kind",
            "pool_tok",
            "pool_vid",
            "pool_w",
        )
    }
    d.update(
        {
            k: np.array([r[k] for r in rows])
            for k in ("n_tok", "n_classes", "n_pool", "dtype", "is_combat")
        }
    )
    d.update(
        n_priv=np.zeros(len(rows), int),
        n_ppool=np.zeros(len(rows), int),
        pcat=d["cat"][:0],
        pcont=d["cont"][:0],
        psec=d["sec"][:0],
    )
    d.update({"p" + k: d[k][:0] for k in ("pool_tok", "pool_vid", "pool_w")})
    return N.to_batch(d, len_buckets=None, opt_buckets=None, priv_buckets=None)
