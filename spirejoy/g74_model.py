"""Separate readout on shared Build Transformer activations. No extra game inputs."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from g27_graph import COEFS
from g56_policy import SEED
from g60_rows import Fresh
from g69_policy import project


def combine(rank, gate, cards):
    """Assign total card mass to gate and conditional logits to rank."""

    def mass(x):
        return x.masked_fill(~cards, -1.0e7).logsumexp(1, keepdim=True)

    return torch.where(
        cards,
        rank + (mass(gate) - mass(rank)),
        torch.where(cards.any(1, keepdim=True), gate, rank),
    )


class Policy(Fresh):
    def __init__(self, arm, warm=False):
        super().__init__(SEED)
        self.warm = warm
        self.edges.requires_grad_(False)
        if arm != "bare":
            self.edges.copy_(torch.tensor(COEFS["strong"]))
        self.take = None if arm == "rank" else deepcopy(self.base.head_ooc)

    def forward(self, b, edge):
        if b.is_combat.all() or not b.dtype.eq(10).any():
            return super().forward(b, edge)
        if b.is_combat.any():
            raise ValueError("mixed towers")
        base = self.base
        x = base.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
        mask = (~b.pad)[:, None, None, :]
        h = self.norm(self.build(base.blocks[0](x, mask), mask))
        args = (
            h.gather(1, b.cls_pos[..., None].expand(-1, -1, h.shape[2])),
            h[:, 0],
            base.kind(b.cls_kind),
        )
        cards = b.cls_kind.eq(17) & b.dtype[:, None].eq(10)
        rank = base.head_ooc(*args)
        raw = rank if self.take is None else combine(rank, self.take(*args), cards)
        bias = edge @ self.edges
        # Stage 2 uses g69_policy.policy to apply the conditional projection.
        return project(raw, bias, cards, 1.0) if self.warm else raw + bias

    def export(self, folder):
        hashes = super().export(folder)
        dest = folder / "gate.e2ew"
        if self.take is None:
            if dest.exists():
                raise ValueError("unexpected extra head")
            return hashes
        original = self.base.head_ooc
        try:
            # Serialize a second view of the shared backbone for the existing CPU reader.
            self.base.head_ooc = self.take
            with TemporaryDirectory(dir=folder) as d:
                hashes["gate"] = super().export(Path(d))["build"]
                (Path(d) / "build.e2ew").replace(dest)
        finally:
            self.base.head_ooc = original
        return hashes
