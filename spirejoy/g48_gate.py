"""Estimate the value of the conditional card policy over skipping, out of fold."""

import numpy as np
import torch
from torch import nn

from g33_fixed import prob
from g45_train import loss
from g46_diagnose import preference
from g46_train import paired
from g47_train import arrays
from g48_features import menu
from g48_train import network, save


def crossfit(rows):
    x, raw, g, mask, w, _ = arrays(rows, "rank")
    z = torch.empty_like(raw)
    writes = torch.zeros(len(rows), dtype=torch.int)
    slopes = []
    # Both heroes at an opening remain in one fold.
    folds = torch.tensor([(r["case"] // 2) % 4 for r in rows])
    for fold in range(4):
        train = torch.where(folds != fold)[0]
        valid = torch.where(folds == fold)[0]
        net = network(x.size(2))
        gamma = nn.Parameter(torch.tensor(1.0))
        params = [*net.parameters(), gamma]
        opt = torch.optim.Adam(params, lr=0.01, eps=1e-6)
        for _ in range(20):
            for ix in train[torch.randperm(len(train))].split(128):
                opt.zero_grad(set_to_none=True)
                d = net(x[ix]).squeeze(-1)
                cost = loss(d, raw[ix] + gamma * g[ix], mask[ix], w[ix], False)
                cost.backward()
                nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                opt.step()
        with torch.no_grad():
            z[valid] = raw[valid] + net(x[valid]).squeeze(-1) + gamma * g[valid]
            slopes.append(gamma.item())
            writes[valid] += 1
    if not (writes == 1).all():
        raise ValueError("out-of-fold assignment")
    return [a[: r["n_classes"]] for r, a in zip(rows, z.numpy(), strict=True)], slopes


def example(row, z):
    take = row["cls_kind"] == 17
    skip = row["cls_kind"] == 18
    if skip.sum() != 1 or not take.any():
        return None
    x, _ = menu(row, z)
    q = preference(row, "new")
    # Expected utility, never hindsight max. No IDs or graph agreement in targets.
    adv = (q[:, take] @ prob(z[take]) - q[:, skip][:, 0]).mean()
    return x, np.clip(adv / 0.025, -4.0, 4.0)


def fit():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, info = paired("train")
    pred, gains = crossfit(rows)
    data = [
        item
        for r, z in zip(rows, pred, strict=True)
        if (item := example(r, z)) is not None
    ]
    x, y = [
        torch.tensor(np.asarray(v), dtype=torch.float32)
        for v in zip(*data, strict=True)
    ]
    net = network(x.size(1))
    opt = torch.optim.Adam(net.parameters(), lr=0.004, eps=1e-6)
    history = []
    for _ in range(20):
        total = 0.0
        for ix in torch.randperm(len(x)).split(128):
            opt.zero_grad(set_to_none=True)
            error = (net(x[ix]).squeeze(1) - y[ix]).square().mean()
            error.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            total += error.item() * len(ix)
        history.append(total / len(x))
    save(
        net,
        "accept",
        history,
        {
            "paired": info["paired"],
            "menus": len(x),
            "positive": int((y > 0).sum()),
            "fold_gain": gains,
        },
        ("g48_gate.py", "g47_train.py", "g46_diagnose.py", "g46_train.py"),
    )


if __name__ == "__main__":
    fit()
