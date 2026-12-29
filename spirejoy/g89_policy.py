"""Online self-distillation and within-hero ordering of marginal draft value."""

from random import Random

import torch
from torch.nn import functional as F

from g26_model import batch
from g83_policy import update
from g85_policy import examples
from g86_policy import Gradients, labels
from g88_policy import PRIVATE, extras

SIZE, REPEATS = 64, 12


class Tutor:
    """Use only this batch's own successful, search-assisted fight decisions."""

    def __init__(self, net):
        self.net = net
        self.params = [
            p
            for k, p in net.named_parameters()
            if k.startswith(PRIVATE) and p.requires_grad
        ]
        self.opt = torch.optim.Adam(self.params, lr=0.0005, eps=1e-6)

    def learn(self, data, i):
        rows = []
        counts = {"raw": 0, "assisted": 0, "pairs_raw": 0}
        for (a, u), (b, v) in zip(data[::2], data[1::2], strict=True):
            if a["raw"] != b["raw"]:
                raise ValueError("different search modes")
            counts["pairs_raw"] += int(a["raw"])
            for r in u + v:
                if not r["is_combat"]:
                    continue
                if a["raw"] == ("edge" in r) or a["raw"] == ("solved89" in r):
                    raise ValueError("wrong combat context")
                counts["raw" if a["raw"] else "assisted"] += 1
                if not a["raw"] and r["solved89"]:
                    rows.append(
                        {k: v for k, v in r.items() if k not in ("edge", "branches")}
                    )
        if not rows:
            raise ValueError("empty training batch")
        net = self.net
        frozen = {
            k: p.detach().clone()
            for k, p in net.named_parameters()
            if not k.startswith(PRIVATE)
        }
        net.zero_grad(set_to_none=True)
        rng = Random(89000 + i)
        losses = []
        for _ in range(REPEATS):
            b, e, z, mask = batch(rng.sample(rows, min(SIZE, len(rows))))
            if e.any() or not b.is_combat.all():
                raise ValueError("expected unaided combat logits")
            self.opt.zero_grad(set_to_none=True)
            teacher = z.masked_fill(~mask, -1e7).log_softmax(1)
            pred = net(b, e).masked_fill(~mask, -1e7).log_softmax(1)
            loss = (teacher.exp() * (teacher - pred)).sum(1).mean()
            loss.backward(inputs=self.params)
            torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
            self.opt.step()
            losses.append(float(loss.detach()))
        if any(
            not torch.equal(frozen[k], p)
            for k, p in net.named_parameters()
            if k in frozen
        ):
            raise ValueError("unexpected change outside combat tower")
        net.zero_grad(set_to_none=True)
        return dict(counts, eligible=len(rows), loss=losses)


def advantage(row):
    kinds = list(row["cls_kind"])
    if len(kinds) != row["n_classes"] or len(row["branches"]) != len(kinds):
        raise ValueError("missing option")
    if kinds.count(18) != 1 or 17 not in kinds or set(kinds) - {17, 18}:
        return None
    values = torch.tensor(
        [[(s["joy"] + s["won"]) / 2 for s in a["streams"]] for a in row["branches"]]
    )
    if values.shape[1] != 4 or not values.isfinite().all():
        raise ValueError("incomplete return")
    diff = values[kinds.index(18), 1:] - values[torch.tensor(kinds) == 17, 1:].mean(0)
    gap = float(diff.mean())
    if abs(gap) < 1e-5 or int((gap * diff > 0).sum()) < 2:
        return None
    return gap


def stopping(data):
    for meta, seq in data:
        for r in seq:
            if r["dtype"] != 10 or "branches" not in r:
                continue
            d = advantage(r)
            if d is not None:
                yield (
                    {k: v for k, v in r.items() if k not in ("edge", "branches")},
                    (meta["hero"], r["n_classes"]),
                    d,
                )


def order_loss(net, items):
    pairs = [
        (i, j)
        for i, (_, a, d) in enumerate(items)
        for j, (_, b, f) in enumerate(items)
        if a == b and d > 0 > f
    ]
    if not pairs:
        return None
    b, e, _, mask = batch([r for r, _, _ in items])
    z = net(b, e)
    if e.any() or not b.dtype.eq(10).all():
        raise ValueError("invalid stopping input")
    stop = z.masked_fill(~(b.cls_kind.eq(18) & mask), -1e7).logsumexp(1)
    take = z.masked_fill(~(b.cls_kind.eq(17) & mask), -1e7).logsumexp(1)
    i, j = torch.tensor(pairs).T
    odds = stop - take
    # No preferred intercept, action rate, deck length or named card.
    return F.softplus(odds[j] - odds[i]).mean()


class Ordering(Gradients):
    def __init__(self, *args, stops):
        super().__init__(*args)
        self.stops = stops
        self.orders = []

    def zero_grad(self, set_to_none):
        super().zero_grad(set_to_none)
        loss = order_loss(self.net, self.stops)
        if loss is not None:
            (0.06 * loss).backward()
            self.orders.append(float(loss.detach()))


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
    live = list(stopping(data))
    prior = memory.setdefault("stop", [])
    stops = (
        live + Random(89800 + i).sample(prior, min(48, len(prior)))
        if arm == "full"
        else []
    )
    prior.extend(live)
    learner = Ordering(net, opt, current + past, {"combat": menus}, stops=stops)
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
    stats["orders"] = {
        "positive": sum(d > 0 for _, _, d in live),
        "negative": sum(d < 0 for _, _, d in live),
        "loss": learner.orders[: stats["steps"]],
    }
    return stats
