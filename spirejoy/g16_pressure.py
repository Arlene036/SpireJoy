"""Local loss derivative along a virtual change of the fixed draft prior."""

from collections import Counter
from pathlib import Path

import numpy as np

from g14_model import conditional
from g15_collect import ROLES, START, write
from g15_fit import (
    ALPHA,
    direct,
    explore,
    initialize,
    load,
    network,
    objective,
    training_data,
)
from g15_model import signal
from g16_fit import training, verified
from kg_fit import MASS, PENALTY


def derivative(net, data, key, col):
    import torch

    from loom_net import clipped

    report = verified(key)
    strength = report["lambda"]
    draft = [b for b in training_data(data, None, col) if not b["route"]]
    initialize(net, draft)
    logs = {h: Counter() for h in ROLES}
    actual = Counter()
    for b in draft:
        raw = b["initial"]
        # One virtual scalar per menu. Detach the reference policy before
        # differentiating, exactly as at the first update of the trained actor.
        x = torch.full_like(raw[:, :1], strength, requires_grad=True)
        active = b["mapped"] & b["graph"].ne(0).any(-1)
        proposed = raw + active * signal(b["graph"]) * x / b["temp"][:, None]
        z = conditional(raw, proposed, b["mapped"] & active.any(1, keepdim=True))
        torch.testing.assert_close(z, direct(b, raw, strength))
        p = explore(z, b).log_softmax(1)
        old = b["old"]
        loss = {
            "ppo": -MASS[0] * (clipped(p, old, b["action"], b["adv"]) @ b["weight"]),
            "kl": MASS[0] * PENALTY[0] * ((old.exp() * (old - p)).sum(1) @ b["weight"]),
        }
        if b["pref"] is not None:
            loss["rank"] = (
                ALPHA * 0.5 * objective(z, z.detach(), b["rank_weight"], True)
            )
        for k, v in loss.items():
            actual[k] += v.detach().item()
            g = torch.autograd.grad(v, x, retain_graph=True)[0]
            for ((h, _), _), d in zip(b["ids"], g, strict=True):
                logs[ROLES[h]][k] += d.item()
    row = report["history"][0]
    ratio, kl, _ = row["values"][0]
    np.testing.assert_allclose(
        [actual["ppo"], actual["kl"], actual["rank"]],
        [-MASS[0] * ratio, MASS[0] * PENALTY[0] * kl, ALPHA * 0.5 * row["ranking"]],
        atol=1e-6,
        rtol=1e-5,
    )
    all_roles = Counter()
    for r in logs.values():
        all_roles.update(r)
    logs["all"] = all_roles
    for r in logs.values():
        r["total"] = sum(r.values())
    return {"lambda": strength, "derivative": logs, "terms": actual}


def main():
    import torch

    torch.set_num_threads(2)
    net = network(START)[0]
    data = training(load(net), "graph")
    output = {
        k: derivative(net, data, k, c)
        for k, c in (("guide", 2), ("win", 0), ("strong", 2))
    }
    print(output)
    write(Path("results/graph16-pressure.json"), output)


if __name__ == "__main__":
    main()
