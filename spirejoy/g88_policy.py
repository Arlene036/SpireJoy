"""Learn fight outcomes on all-legal independent menus, never imitate the actor."""

from collections import Counter
from random import Random

import numpy as np
import torch

from g83_policy import update
from g85_policy import examples
from g86_policy import Gradients, differences, labels, pair_loss
from g88_bank import ROOT, subset

PRIVATE = ("base.blocks.1.", "base.norm.", "base.head_combat.")
EPOCHS = 8
SIZE = 32


def example(r):
    w = differences([r["results"]])
    if (w is None) != (r["status"] != "live"):
        raise ValueError("outcome mismatch")
    if w is None:
        return None
    with np.load(ROOT / f"{r['opening']}.npz", allow_pickle=False) as f:
        row = {k: v.item() if v.ndim == 0 else v for k, v in f.items()}
    if (
        not row["is_combat"]
        or row["index"] != r["at"]
        or row["n_classes"] != r["n"]
        or "edge" in row
    ):
        raise ValueError("wrong decision")
    row.update(a=0, logits=np.zeros(r["n"], np.float32))
    return row, w


def extras(records, arm, i):
    group = subset(records, 2 if arm == "broad" else 8, i)
    items = [x for r in group if (x := example(r)) is not None]
    return items, Counter(
        menus=len(group),
        options=sum(r["n"] for r in group),
        streams=len(group),
        missing=sum(r["status"] == "unknown" for r in group),
        informative=len(items),
    )


def practice(net, items):
    parameters = dict(net.named_parameters())
    flags = {k: p.requires_grad for k, p in parameters.items()}
    before = {k: p.detach().clone() for k, p in parameters.items()}
    private = []
    for k, p in parameters.items():
        if k.startswith(PRIVATE) and flags[k]:
            private.append(p)
        else:
            p.requires_grad_(False)
    opt = torch.optim.Adam(private, lr=0.00065, eps=1e-6)
    if not items or net.warm:
        raise ValueError("expected combat practice after J pretraining")
    record = {"count": len(items), "steps": 0, "loss": []}
    for epoch in range(EPOCHS):
        order = Random(88000 + epoch).sample(items, len(items))
        total = 0.0
        for j in range(0, len(order), SIZE):
            chunk = order[j : j + SIZE]
            # Exactly the masks and homogeneous batches of the online pair objective.
            b, e, w = Gradients(net, opt, [], {"combat": chunk}).fights["combat"]
            if not b.is_combat.all():
                raise ValueError("only combat examples allowed")
            opt.zero_grad(set_to_none=True)
            loss = pair_loss(net(b, e), w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(private, 0.5, error_if_nonfinite=True)
            opt.step()
            total += float(loss.detach()) * len(chunk)
            record["steps"] += 1
        record["loss"].append(total / len(order))
    net.zero_grad(set_to_none=True)
    changed = []
    for k, p in parameters.items():
        p.requires_grad_(flags[k])
        if not torch.equal(before[k], p):
            changed.append(k)
    if not changed or any(not k.startswith(PRIVATE) for k in changed):
        raise ValueError("wrong parameters changed")
    return dict(record, changed=changed)


def joint(net, opt, data, anchor, memory, i, arm, records):
    groups, counts = labels(data)
    freq = {k: v for k, v in counts.items() if "/lead" in k}
    if len(freq) != 4:
        raise ValueError("missing online roots")
    fresh, freq["bank/lead88"] = extras(records, arm, i - 64)
    group = groups["combat"] + fresh
    current = list(examples(data, False))
    old = memory.setdefault("cards", [])
    past = Random(8400 + i).sample(old, min(22, len(old)))
    history = memory.setdefault("combat", [])
    menus = group + Random(8600 + i).sample(history, min(16, len(history)))
    history.extend(group)
    learner = Gradients(net, opt, current + past, {"combat": menus})
    stats = update(net, learner, data, "strict", anchor)
    old.extend(current)
    stats["replay"] = {
        "new": len(current),
        "old": len(past),
        "total": len(old),
        "ce": learner.losses[: stats["steps"]],
    }
    stats["aux86"] = {
        "combat": {
            "new": len(group),
            "used": len(menus),
            "loss": learner.history["combat"][: stats["steps"]],
        }
    }
    stats["availability"] = freq
    return stats
