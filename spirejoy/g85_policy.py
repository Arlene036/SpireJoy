"""Conditional card learning from held streams, with a matched entropy control."""

from random import Random

import torch

from g26_model import batch
from g83_policy import update
from g84_policy import WEIGHT, JointGradients, target


def examples(data, flat):
    for _, seq in data:
        for r in seq:
            if r["dtype"] != 10 or "branches" not in r:
                continue
            if len(r["branches"]) != r["n_classes"]:
                raise ValueError("missing legal option")
            choices = [
                a for k, a in zip(r["cls_kind"], r["branches"], strict=True) if k == 17
            ]
            if len(choices) < 2:
                continue
            q = target(choices)
            if q is None:
                continue
            if flat:
                q = torch.full_like(q, 1 / len(q))
            yield {k: v for k, v in r.items() if k not in ("branches", "edge")}, q


def conditional(z, mask, kinds, targets):
    card = mask & kinds.eq(17)
    n = card.sum(1).tolist()
    if any(v < 2 for v in n) or n != [len(q) for q in targets]:
        raise ValueError("target and card set disagree")
    y = torch.cat(targets)
    logp = z.masked_fill(~card, -torch.inf).log_softmax(1)
    return -(y * logp[card]).sum() / len(n)


class CardGradients(JointGradients):
    def zero_grad(self, set_to_none):
        self.opt.zero_grad(set_to_none=set_to_none)
        if self.items:
            rows, labels = zip(*self.items, strict=True)
            b, edges, _, mask = batch(rows)
            if edges.any() or self.net.warm or not b.dtype.eq(10).all():
                raise ValueError("expected raw stage-two draft scores only")
            loss = conditional(self.net(b, edges), mask, b.cls_kind, labels)
            self.losses.append(float(loss.detach()))
            (WEIGHT * loss).backward()


def joint(net, opt, data, anchor, memory, i, arm):
    if arm not in ("rank", "flat", "late"):
        raise ValueError(arm)
    current = list(examples(data, arm == "flat"))
    past = Random(8400 + i).sample(memory, min(22, len(memory)))
    learner = CardGradients(net, opt, current + past)
    stats = update(net, learner, data, "strict", anchor)
    memory.extend(current)
    stats["replay"] = {
        "new": len(current),
        "old": len(past),
        "total": len(memory),
        "ce": learner.losses[: stats["steps"]],
    }
    return stats
