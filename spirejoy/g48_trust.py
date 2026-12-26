"""Follow-up only. Project paired returns onto a policy close to the parent."""

import numpy as np
import torch

from g33_fixed import prob
from g48_features import option
from g48_train import network, read, save, utility

TEMPERATURE = 0.05


def target(row):
    z = np.asarray(row["logits"], float)
    q = utility(row, "long").mean(0)
    return prob(z + (q - q.max()) / TEMPERATURE)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, info = read("train")
    rows = [r for r in rows if r["dtype"] == 1]
    n = len(rows)
    width = max(r["n_classes"] for r in rows)
    x = np.zeros((n, width, option(rows[0]).shape[1]), np.float32)
    z = np.full((n, width), -1e9, np.float32)
    p = np.zeros_like(z)
    for i, r in enumerate(rows):
        k = r["n_classes"]
        x[i, :k] = option(r)
        z[i, :k] = r["logits"]
        p[i, :k] = target(r)
    x, z, p = map(torch.from_numpy, (x, z, p))
    net = network(x.size(2))
    opt = torch.optim.Adam(net.parameters(), lr=0.004, eps=1e-6)
    history = []
    for _ in range(20):
        total = 0.0
        for ix in torch.randperm(n).split(96):
            opt.zero_grad(set_to_none=True)
            pred = z[ix] + net(x[ix]).squeeze(-1)
            loss = torch.nn.functional.kl_div(
                pred.log_softmax(-1), p[ix], reduction="batchmean"
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += loss.item() * len(ix)
        history.append(total / n)
    save(
        net,
        "trust",
        history,
        {**info, "train_menus": n, "temperature": TEMPERATURE},
        ("g48_trust.py", "g33_fixed.py"),
    )


if __name__ == "__main__":
    main()
