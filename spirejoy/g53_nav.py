"""A public-state Transformer trained only on paired map choice returns."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g49_train import cycle
from g52_train import soft, start
from g53_data import BASE, rows
from v8_collect import digest

ROUTES = ("terminal", "progress")
EPOCHS = 12
STEPS = 32


def qvalues(v, variant):
    # Outcome columns: win, terminal rule score, fights, acts, final floor.
    q = (v[..., 0] + v[..., 1]) * 0.5
    if variant == "progress":
        q = q + 0.25 * v[..., 3] + 0.015 * v[..., 4]
    elif variant != "terminal":
        raise ValueError(variant)
    return q.mean(axis=0)


def counts(data):
    return {
        "cases": len(data),
        "options": sum(x["n_classes"] for x in data),
        "wins": int(sum(x["returns"][:, :, 0].sum() for x in data)),
        "act1": int(sum((x["returns"][:, :, 3] > 0).sum() for x in data)),
    }


def train(variant, data):
    net, model = start()
    # Maps use the regular build path. All graph inputs and weights are zero.
    net.edges.zero_()
    net.link.requires_grad_(False)
    for r in data:
        y = soft(qvalues(r["returns"], variant) / 0.02)
        r["y"] = torch.tensor(y, dtype=torch.float32)
    groups = [[r for r in data if r["hero"] == h] for h in HEROES]
    rng = np.random.default_rng(53271)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.005)
    history = []
    for i in range(EPOCHS):
        order = [cycle(group, 16 * STEPS, rng) for group in groups]
        vals = []
        for j in range(STEPS):
            items = order[0][16 * j : 16 * (j + 1)] + order[1][16 * j : 16 * (j + 1)]
            b, e, _, mask = batch(items)
            labels = torch.nn.utils.rnn.pad_sequence(
                [r["y"] for r in items], batch_first=True
            )
            z = net(b, e).masked_fill(~mask, -1e7)
            loss = torch.nn.functional.cross_entropy(z, labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 0.6, error_if_nonfinite=True
            )
            opt.step()
            vals.append(loss.item())
        history.append(float(np.mean(vals)))
        if i % 4 == 3:
            print(variant, i + 1, history[-1], flush=True)
    p = BASE / variant
    rec = {
        "variant": variant,
        "pre": model["tensor"],
        "code": digest(Path(__file__)),
        "data": digest(BASE / "train/complete.json"),
        "weights": checkpoint(net, p),
        "tensor": digest(p / "scratch.pt"),
        "history": history,
        "counts": [counts(g) for g in groups],
    }
    (p / "training.json").write_text(encode(rec))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = list(rows("train"))
    print(counts(data), flush=True)
    for k in ROUTES:
        train(k, data)
