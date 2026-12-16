"""Matched-data capacity experiment. Event prediction only, never action selection."""

import json
import random
import sys

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from v2_env import ROLES
from v4_audit import labels
from v4_data import TRAIN, D
from v4_explore import origin
from v4_net import BuildPolicy
from v4_train import guard, sample
from v5_model import TransformerPolicy

DEST = D / "train" / "capacity"
INIT = (571, 572, 573)
VARIANTS = ("mlp_pool", "cross", "transformer")
EPOCHS = 8


class Local(nn.Module):
    """A wider position-wise MLP as a parameter-matched control."""

    def __init__(self):
        super().__init__()
        self.ff = nn.Sequential(
            nn.LayerNorm(48), nn.Linear(48, 576), nn.GELU(), nn.Linear(576, 48)
        )

    def forward(self, h):
        return h + self.ff(h)


class Probe(nn.Module):
    def __init__(self, version):
        super().__init__()
        if version not in VARIANTS:
            raise ValueError(version)
        base = TransformerPolicy() if version == "transformer" else BuildPolicy()
        self.inp, self.sec, self.kind = base.inp, base.sec, base.kind
        self.mix = base.mix
        self.body, self.engine = base.body, base.engine
        if version == "mlp_pool":
            self.mix = nn.Sequential(self.mix, Local(), nn.LayerNorm(48))
        else:
            self.q, self.key = base.q, base.key

    def forward(self, rows):
        x, sec, kind, idx, y = zip(*rows, strict=True)
        pad = (
            torch.arange(max(map(len, x)))[None, :]
            >= torch.tensor(list(map(len, x)))[:, None]
        )
        h = self.inp(pad_sequence(x, batch_first=True))
        h = h + 0.14 * (
            self.sec(pad_sequence(sec, batch_first=True))
            + self.kind(pad_sequence(kind, batch_first=True))
        )
        for layer in self.mix:
            if isinstance(layer, nn.TransformerEncoderLayer):
                h = layer(h, src_key_padding_mask=pad)
            else:
                h = layer(h)
        q = h[torch.arange(len(rows)), torch.stack(idx)]
        logits = (
            (self.q(q)[:, None, :] * self.key(h)).sum(-1) / 6.93
            if hasattr(self, "q")
            else h.new_zeros(pad.shape)
        )
        w = logits.masked_fill(pad, -torch.inf).softmax(-1)
        context = (w[:, :, None] * h).sum(1)
        mix = self.body(torch.cat([q, context, q * context], dim=1))
        return self.engine(mix), torch.stack(y)


def examples(d):
    for j, z in labels(d):
        x, sec, kind, idx, _ = sample(d, j)
        yield x, sec, kind, idx[d["path"][j]["selected"]], torch.from_numpy(z)


def fit():
    torch.set_num_threads(1)
    sys.addaudithook(guard)
    DEST.mkdir(parents=True, exist_ok=True)
    meta = json.loads((D / "training.json").read_text())
    rows = []
    for c in ROLES:
        for i, s in enumerate(TRAIN):
            rows.extend(examples(origin(meta, c, i, s)))
    log = {
        "examples": len(rows),
        "epochs": EPOCHS,
        "initializations": list(INIT),
        "parameters": {},
        "training_bce": {},
    }
    for seed in INIT:
        for name in VARIANTS:
            torch.manual_seed(seed)
            rng = random.Random(seed + 7000)
            model = Probe(name)
            log["parameters"][name] = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=0.0007)
            data = rows.copy()
            losses = []
            for _ in range(EPOCHS):
                rng.shuffle(data)
                total = 0
                for i in range(0, len(data), 64):
                    logits, y = model(data[i : i + 64])
                    loss = F.binary_cross_entropy_with_logits(logits, y)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        model.parameters(), 0.5, error_if_nonfinite=True
                    )
                    opt.step()
                    total += len(y) * loss.item()
                losses.append(total / len(data))
            log["training_bce"][f"{name}_{seed}"] = losses
            print(name, seed, losses, flush=True)
            torch.save(model.state_dict(), DEST / f"{name}_{seed}.pt")
    (DEST / "train.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    fit()
