"""Pairwise survival on self-play alternatives. Independent of terminal JoyRM."""

from collections import Counter
from random import Random

import torch
from torch.nn import functional as F

from g26_model import batch
from g83_policy import update
from g85_policy import CardGradients, examples

WEIGHT = {"combat": 0.03, "draft": 0.02}
ACTIVE = {"wide": (), "fight": ("combat",), "full": ("combat", "draft"), "binary": ()}


def differences(streams):
    """One unit of weight per informative menu, split equally over its streams."""
    weights = None
    for trial in streams:
        if any(x is None for x in trial):
            continue
        y = torch.tensor(trial, dtype=torch.float)
        if not ((y == 0) | (y == 1)).all():
            raise ValueError("nonbinary fight")
        better = y[:, None].gt(y[None, :]).float()
        if better.any():
            q = better / better.sum()
            weights = q if weights is None else weights + q
    return weights / weights.sum() if weights is not None else None


def labels(data):
    out = {f: [] for f in WEIGHT}
    frequencies = {}
    for meta, rows in data:
        for r in rows:
            if "branches" not in r or (not r["is_combat"] and r["dtype"] != 10):
                continue
            family = "combat" if r["is_combat"] else "draft"
            n = r["n_classes"]
            streams = list(
                zip(
                    *[
                        [z["next_clear"] for z in option["streams"]]
                        for option in r["branches"]
                    ],
                    strict=True,
                )
            )
            if len(streams) != (4 if family == "draft" else 1) or len(streams[0]) != n:
                raise ValueError("missing alternative")
            if family == "draft":
                streams = streams[1:]
            weights = differences(streams)
            counts = frequencies.setdefault(
                meta["hero"] + "/" + meta["kind"], Counter()
            )
            counts.update(
                menus=1,
                streams=len(streams),
                missing=sum(None in s for s in streams),
                informative=int(weights is not None),
            )
            if weights is not None:
                counts.update(conflicts=int(((weights > 0) & (weights.T > 0)).any()))
                out[family].append(
                    (
                        {k: v for k, v in r.items() if k not in ("branches", "edge")},
                        weights,
                    )
                )
    return out, frequencies


def pair_loss(z, weights):
    return (F.softplus(z[:, None, :] - z[:, :, None]) * weights).sum((1, 2)).mean()


class Gradients(CardGradients):
    def __init__(self, net, opt, cards, groups):
        super().__init__(net, opt, cards)
        self.fights = {}
        self.history = {k: [] for k in groups}
        for k, items in groups.items():
            if not items:
                continue
            rows, weights = zip(*items, strict=True)
            b, e, _, mask = batch(rows)
            if net.warm or e.any() or bool(b.is_combat.any()) != (k == "combat"):
                raise ValueError("raw homogeneous stage-two batch required")
            w = torch.zeros((*mask.shape, mask.shape[1]))
            for j, t in enumerate(weights):
                n = int(mask[j].sum())
                if t.shape != (n, n):
                    raise ValueError("invalid pair mask")
                w[j, :n, :n] = t
            self.fights[k] = (b, e, w)

    def zero_grad(self, set_to_none):
        super().zero_grad(set_to_none)
        for k, (b, e, w) in self.fights.items():
            loss = pair_loss(self.net(b, e), w)
            self.history[k].append(float(loss.detach()))
            (WEIGHT[k] * loss).backward()


def joint(net, opt, data, anchor, memory, i, arm):
    groups, freq = labels(data)
    if arm == "binary":
        stats = update(net, opt, data, "win", anchor)
    else:
        current = list(examples(data, False))
        old = memory.setdefault("cards", [])
        past = Random(8400 + i).sample(old, min(22, len(old)))
        menus = {}
        for f in ACTIVE[arm]:
            history = memory.setdefault(f, [])
            menus[f] = groups[f] + Random(8600 + i).sample(
                history, min(16, len(history))
            )
            history.extend(groups[f])
        learner = Gradients(net, opt, current + past, menus)
        stats = update(net, learner, data, "strict", anchor)
        old.extend(current)
        stats["replay"] = {
            "new": len(current),
            "old": len(past),
            "total": len(old),
            "ce": learner.losses[: stats["steps"]],
        }
        stats["aux86"] = {
            f: {
                "new": len(groups[f]),
                "used": len(menus[f]),
                "loss": learner.history[f][: stats["steps"]],
            }
            for f in menus
        }
    stats["availability"] = freq
    return stats
