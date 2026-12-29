"""Learn unprojected menu scores from replicated self-play, never human moves."""

from random import Random

import torch

from g26_model import batch
from g83_policy import update

TEMP = 0.015
WEIGHT = 0.08


def target(branches):
    if len(branches) < 2 or any(len(x["streams"]) != 4 for x in branches):
        raise ValueError("each option needs factual + three other streams")
    scores = torch.tensor(
        [sum((x["joy"] + x["won"]) / 2 for x in a["streams"][1:]) / 3 for a in branches]
    )
    if not torch.isfinite(scores).all():
        raise ValueError("unknown reward")
    if float(scores.max() - scores.min()) < 1e-8:
        return None
    return ((scores - scores.mean()) / TEMP).softmax(0)


def examples(data):
    for _, seq in data:
        for r in seq:
            if r["dtype"] != 10 or "branches" not in r:
                continue
            if len(r["branches"]) != r["n_classes"]:
                raise ValueError("missing option")
            dist = target(r["branches"])
            if dist is not None:
                yield (
                    {k: v for k, v in r.items() if k not in ("branches", "edge")},
                    dist,
                )


def raw_loss(net, items):
    b, edges, _, mask = batch([r for r, _ in items])
    if edges.any() or net.warm or not b.dtype.eq(10).all():
        raise ValueError("expected raw stage-two draft scores only")
    labels = torch.zeros_like(mask, dtype=torch.float)
    labels[mask] = torch.cat([y for _, y in items])
    logp = net(b, edges).masked_fill(~mask, -1e7).log_softmax(1)
    return -(labels * logp).sum(1).mean()


class JointGradients:
    """Accumulate CE before PPO backward, sharing clipping, Adam and KL stops."""

    def __init__(self, net, opt, items):
        self.net = net
        self.opt = opt
        self.items = items
        self.losses = []

    def zero_grad(self, set_to_none):
        self.opt.zero_grad(set_to_none=set_to_none)
        if self.items:
            loss = raw_loss(self.net, self.items)
            self.losses.append(float(loss.detach()))
            (WEIGHT * loss).backward()

    def step(self):
        self.opt.step()


def joint(net, opt, data, anchor, memory, i):
    current = list(examples(data))
    past = Random(8400 + i).sample(memory, min(22, len(memory)))
    learner = JointGradients(net, opt, current + past)
    stats = update(net, learner, data, "strict", anchor)
    memory.extend(current)
    stats["replay"] = {
        "new": len(current),
        "old": len(past),
        "total": len(memory),
        "ce": learner.losses[: stats["steps"]],
    }
    return stats
