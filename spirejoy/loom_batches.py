"""Collation and validation of the frozen-token snapshot."""

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from loom_net import forward


def collate(rows, scale):
    def plain(key, dtype):
        return torch.as_tensor(np.array([r[key] for r in rows]), dtype=dtype)

    def padded(key, dtype, pad=0):
        return pad_sequence(
            [torch.as_tensor(r[key], dtype=dtype) for r in rows],
            batch_first=True,
            padding_value=pad,
        )

    x = padded("x", torch.float)
    pos = padded("at", torch.long)
    z = padded("z", torch.float, -1e7)
    t = torch.tensor([len(r["x"]) for r in rows])
    mask = torch.arange(x.shape[1])[None, :] < t[:, None]
    opt = (
        torch.arange(z.shape[1])[None, :]
        < torch.tensor([len(r["z"]) for r in rows])[:, None]
    )
    if not torch.isfinite(z).all() or not (pos < t[:, None]).all() or pos.min() < 0:
        raise ValueError("invalid menu")
    batch = {
        "x": x,
        "keep": mask[:, None, None, :],
        "route": rows[0]["route"],
        "legal": opt,
        "at": torch.cat([torch.zeros_like(pos[:, :1]), pos], dim=1),
        "kind": padded("kind", torch.long),
        "z": z,
        "old": z.log_softmax(-1),
        "action": plain("action", torch.long),
        "temp": plain("temp", torch.float),
        "weight": plain("weight", torch.float),
        "adv": plain("adv", torch.float),
        "state": plain("state", torch.float),
    }
    if any(r["pair"] is not None for r in rows):
        pairs = torch.zeros(len(rows), 2, z.shape[1], z.shape[1])
        for i, r in enumerate(rows):
            if r["pair"] is not None:
                n = len(r["z"])
                pairs[i, :, :n, :n] = torch.from_numpy(r["pair"]) / scale[:, None, None]
        batch["pair"] = pairs
    return batch


def pack(data, size=48):
    scale = torch.tensor(
        np.sum(
            [abs(r["pair"]).sum(axis=(1, 2)) for r in data if r["pair"] is not None],
            axis=0,
        )
    )
    if scale.shape != (2,) or not (scale > 0).all():
        raise ValueError("missing stable pairs")
    batches = []
    for k in range(3):
        rows = sorted((r for r in data if r["route"] == k), key=lambda r: len(r["x"]))
        batches.extend(
            collate(rows[i : i + size], scale) for i in range(0, len(rows), size)
        )
    return batches


@torch.no_grad()
def check(model, batches):
    err = torch.zeros(2)
    for b in batches:
        z, h = forward(model, b)
        err = torch.maximum(
            err, torch.stack([(z - b["z"]).abs().max(), (h - b["state"]).abs().max()])
        )
        if not (err <= 0.003).all():
            raise ValueError(f"incorrect reconstruction {err.tolist()}")
    return err.tolist()
