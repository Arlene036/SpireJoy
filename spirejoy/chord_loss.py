"""Remove a global sharpening shortcut, then estimate the shared draft readout."""

import numpy as np

from chord_extend import EXTRA, more
from junction_collect import TRAIN_REPS
from junction_data import load, menu
from junction_loss import COEFFICIENT, SMOOTH, relative_bce
from loom_fit import LIMIT

GAIN = 2.0
ANCHOR = 0.5
RIDGE = 0.001


def preferences(payoffs):
    a = np.asarray(payoffs, dtype=float)
    if (
        a.ndim != 2
        or a.shape[0] not in (TRAIN_REPS, TRAIN_REPS + EXTRA)
        or a.shape[1] < 2
        or not ((0 <= a) & (a <= 1)).all()
    ):
        raise ValueError("wrong menu observations")
    diff = a[:, :, None] - a[:, None, :]
    scale = abs(diff) + SMOOTH * (a[:, :, None] + a[:, None, :])
    contrast = np.divide(diff, scale, out=np.zeros_like(diff), where=scale > 0)
    return (1 + contrast.mean(0)) / 2


def batch():
    import torch

    from loom_batches import collate

    data = load()
    extra = more(data)
    b = collate([menu(m) for m in data], None)
    k, n = b["legal"].shape
    y = torch.full((k, 2, n, n), 0.5)
    for j, m in enumerate(data):
        w = m["n"]
        r = np.asarray(m["outcomes"] + extra.get(m["key"], []), float)
        for col in (0, 1):
            y[j, col, :w, :w] = torch.tensor(preferences(r[:, :, col]))
    return b, y


def center(z, legal):
    masked = z.masked_fill(~legal, 0)
    mean = masked.sum(1, keepdim=True) / legal.sum(1, keepdim=True)
    return (masked - mean).masked_fill(~legal, 0)


def projected(z, old, legal):
    x, u = center(old, legal), center(z, legal)
    return u - x * ((x * u).sum() / x.square().sum().clamp_min(1e-12))


def fork_loss(model, pair, col, train):
    import torch

    from loom_net import forward

    b, y = pair
    with torch.set_grad_enabled(train):
        z, _ = forward(model, b)
        r = projected(z, b["z"], b["legal"])
        loss = relative_bce(r, b["legal"], y[:, col])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite gradient target")
        if train:
            (COEFFICIENT * loss).backward()
    return loss.item()


def solve(phi, z, pairs, rhs, w):
    """Inputs contain sqrt weights. Equality fixes pooled old-logit slope at one."""
    import torch

    h = pairs.T @ pairs + ANCHOR * (phi.T @ phi)
    h.diagonal().add_(RIDGE)
    b = pairs.T @ rhs + ANCHOR * (phi.T @ z) + RIDGE * w
    c = phi.T @ z
    u, v = torch.linalg.solve(h, torch.stack([b, c], 1)).unbind(1)
    if c @ v <= 1e-12 or c @ w <= 1e-12:
        raise ValueError("no parent direction")
    return w * (z @ z / (c @ w)), u + v * ((z @ z - c @ u) / (c @ v))


def features(model, b):
    from loom_net import forward

    if b["route"] != 0:
        raise ValueError("draft menus only")
    x = []
    hook = model.draft_out.register_forward_pre_hook(lambda _, args: x.append(args[0]))
    try:
        z, _ = forward(model, b)
    finally:
        hook.remove()
    h = x[0].double() / b["temp"].double()[:, None, None]
    mask = b["legal"]
    h = h - (h * mask[..., None]).sum(1, keepdim=True) / mask.sum(1)[:, None, None]
    w = model.draft_out.weight.detach().double().flatten()
    if (center(z.double(), mask)[mask] - h[mask] @ w).abs().max() > 1e-4:
        raise ValueError("inconsistent readout")
    return h


def adjust(model, rows, pair, col):
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        weight = model.draft_out.weight
        w = weight.detach().double().flatten().clone()
        design, base, chunks = [], [], []
        for b in rows:
            if b["route"] != 0:
                continue
            h = features(model, b)
            legal, old, mass = b["legal"], b["z"].double(), b["weight"].double()
            s = (mass / legal.sum(1)).sqrt()
            design.append((h * s[:, None, None])[legal])
            base.append((center(old, legal) * s[:, None])[legal])
            chunks.append((h, legal, old.log_softmax(-1), mass))
        phi, z = torch.cat(design), torch.cat(base)
        if abs(sum(m.sum() for _, _, _, m in chunks).item() - 1) > 1e-4:
            raise ValueError("invalid weights")
        b, y = pair
        h = features(model, b)
        legal = b["legal"]
        idx = torch.triu(legal[:, :, None] & legal[:, None, :], 1)
        g, i, j = idx.nonzero().T
        s = (1 / (idx.sum((1, 2))[g].double() * len(h))).sqrt()
        a = (h[g, i] - h[g, j]) * s[:, None]
        old = b["z"].double()
        target = old[g, i] - old[g, j] + GAIN * y[g, col, i, j].double().logit()
        rhs = target * s
        start, end = solve(phi, z, a, rhs, w)

        def kl(v):
            total = 0
            for f, mask, p, mass in chunks:
                q = F.log_softmax((f @ v).masked_fill(~mask, -1e7), dim=1)
                total += (p.exp() * (p - q)).sum(1) @ mass
            return total.item()

        cap = LIMIT["draft"] * 0.95
        if kl(start) > cap:
            raise ValueError("unreachable trust region")
        lo, hi = 0.0, 1.0
        if kl(end) <= cap:
            lo = 1.0
        else:
            for _ in range(22):
                mid = (lo + hi) * 0.5
                if kl(start.lerp(end, mid)) <= cap:
                    lo = mid
                else:
                    hi = mid
        v = start.lerp(end, lo).float().double()
        weight.copy_(v[None, :])

        def stats(u):
            x = phi @ u
            return {
                "slope": float(z @ x / (z @ z)),
                "kl": kl(u),
                "pair_mse": float((a @ u - rhs).square().sum()),
                "rms": float((x - z).norm()),
                "switches": sum(
                    int(
                        (
                            (f @ u).masked_fill(~mask, -1e7).argmax(1) != p.argmax(1)
                        ).sum()
                    )
                    for f, mask, p, _ in chunks
                ),
            }

        return {
            "fraction": lo,
            "menus": sum(len(f) for f, *_ in chunks),
            "before": stats(w),
            "scaled": stats(start),
            "after": stats(v),
        }
