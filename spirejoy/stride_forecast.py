"""Cross-fitted prediction of within-menu resource differences in the next fights.

The fitting operation is differentiable. The predictor has no connection to the
policy outputs at inference and no sign preference over the four outcomes.
"""

from collections import Counter

import numpy as np

from stride_events import AXES, N_TARGETS


def design(panel):
    import torch

    cells = Counter((role, act) for _, role, act, _, _ in panel)
    folds = []
    target = []
    weight = []
    for s, k, a, r, y in panel:
        n = r["n_classes"]
        if (
            n < 2
            or y.shape != (n, N_TARGETS)
            or not np.isfinite(y).all()
            or not np.allclose(y.mean(0), 0)
        ):
            raise ValueError("expected centered paired labels")
        folds.extend([s % 4] * n)
        weight.extend([1 / (len(cells) * cells[k, a] * n)] * n)
        target.extend(y)
    return (
        torch.tensor(folds),
        torch.tensor(weight, dtype=torch.float64),
        torch.from_numpy(np.array(target, dtype=float)),
    )


def representations(model, panel):
    import torch

    from v8_model import pack

    # Capture contextualized option states upstream of the policy head.
    # Reading them here does not introduce a second set of observations.
    buffers = []
    hook = model.build_norm.register_forward_hook(lambda _m, _i, y: buffers.append(y))
    out = []
    try:
        for i in range(0, len(panel), 24):
            rows = [x[3] for x in panel[i : i + 24]]
            batch = pack(rows)
            model(batch, False)
            z = buffers.pop()
            for j, r in enumerate(rows):
                h = z[j, batch.cls_pos[j, : r["n_classes"]]]
                out.append(h - h.mean(0))
    finally:
        hook.remove()
    return torch.cat(out).double()


def solve(x, y, w):
    import torch

    m = x.T * w
    cov = m @ x
    penalty = torch.trace(cov) / 32
    if not torch.isfinite(penalty) or float(penalty.detach()) <= 0:
        raise ValueError("degenerate option embeddings")
    return torch.linalg.solve(cov + penalty * torch.eye(len(cov), dtype=x.dtype), m @ y)


def cross_loss(x, y, weights, folds):
    import torch

    total = 0.0
    for i in range(4):
        test = folds == i
        if not test.any():
            raise ValueError("empty split")
        train = ~test
        w = weights[train]
        co = solve(x[train], y[train], w)
        scale = torch.sqrt(w @ (y[train] ** 2) / w.sum()).clamp_min(0.025)
        diff = (x[test] @ co - y[test]) / scale
        total = total + weights[test] @ diff.square().mean(1)
    return total


def gradients(model, panel):
    import torch

    folds, w, y = design(panel)
    features = representations(model, panel)
    loss = cross_loss(features, y, w, folds)
    grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    active = {
        k: g
        for (k, _), g in zip(model.named_parameters(), grads, strict=True)
        if g is not None
    }
    if not any(k.startswith("build_last.") for k in active) or not any(
        k.startswith("base.blocks.0.") for k in active
    ):
        raise ValueError("missing shared or build gradient")
    if any(k.startswith(("base.head", "draft_out", "base.blocks.3.")) for k in active):
        raise ValueError("auxiliary task entered a policy head")
    return active, float(loss.detach())


def metrics(pred, target, w):
    out = {}
    for j, key in enumerate(AXES[:N_TARGETS]):
        zero = w @ target[:, j] ** 2
        error = w @ (pred[:, j] - target[:, j]) ** 2
        out[key] = {
            "rmse": float(error**0.5),
            "zero": float(zero**0.5),
            "r2": float(1 - error / zero) if zero > 0 else None,
        }
    return out


def transfer(model, train, test, *, observe=None):
    import torch

    if {p[0] for p in train} & {p[0] for p in test}:
        raise ValueError("opening leakage")
    with torch.no_grad():
        _, w, y = design(train)
        x = representations(model, train)
        coef = solve(x, y, w)
        out = {}
        for role in sorted({p[1] for p in test}):
            part = [p for p in test if p[1] == role]
            _, w, y = design(part)
            pred = representations(model, part) @ coef
            out[role] = metrics(pred, y, w)
            if observe is not None:
                for row, forecast in zip(
                    part, pred.split([len(z[4]) for z in part]), strict=True
                ):
                    observe(row, forecast.numpy())
    return out
