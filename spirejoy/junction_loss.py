"""Menu-level relative preferences using stochastic simulator outcomes only."""

import numpy as np

from junction_collect import TRAIN_REPS
from junction_data import load, menu

# Posterior comparison of one positive payoff and a loss is 0.9. A double
# loss or an equal outcome yields 0.5. The relative contrast is scale free.
SMOOTH = 0.25
COEFFICIENT = 0.20


def contrasts(payoffs):
    """[policy streams, options] -> symmetric soft labels, including ties."""
    a = np.asarray(payoffs, float)
    if (
        a.ndim != 2
        or a.shape[0] != TRAIN_REPS
        or a.shape[1] < 2
        or not np.isfinite(a).all()
        or not ((0 <= a) & (a <= 1)).all()
    ):
        raise ValueError("invalid training returns")
    delta = a[:, :, None] - a[:, None, :]
    mass = a[:, :, None] + a[:, None, :]
    scale = abs(delta) + SMOOTH * mass
    p = np.divide(delta, scale, out=np.zeros_like(delta), where=scale > 0)
    return (1 + p.mean(axis=0)) / 2


def batch():
    import torch

    from loom_batches import collate

    # load() never opens the reserved stream.
    data = load()
    b = collate([menu(m) for m in data], None)
    k = len(data)
    width = b["legal"].shape[1]
    p = torch.zeros((k, 2, width, width))
    for i, m in enumerate(data):
        n = m["n"]
        # The fixed high-score evaluation and analyst ratings are excluded.
        r = np.array(m["outcomes"], float)
        for j in (0, 1):
            p[i, j, :n, :n] = torch.tensor(contrasts(r[:, :, j]))
    return b, p


def relative_bce(change, legal, targets):
    """One equal vote per visited state. Both pair orders give the same loss."""
    import torch
    import torch.nn.functional as F

    delta = change[:, :, None] - change[:, None, :]
    mask = torch.triu(legal[:, :, None] & legal[:, None, :], diagonal=1)
    sizes = mask.sum((1, 2))
    if (sizes < 1).any():
        raise ValueError("not enough options")
    bce = F.binary_cross_entropy_with_logits(delta, targets, reduction="none")
    return ((bce * mask).sum((1, 2)) / sizes).mean()


def fork_loss(model, pair, col, train):
    import torch

    from loom_net import forward

    b, y = pair
    with torch.set_grad_enabled(train):
        z, _ = forward(model, b)
        loss = relative_bce(z - b["z"], b["legal"], y[:, col])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite comparison")
        if train:
            (COEFFICIENT * loss).backward()
    return loss.item()
