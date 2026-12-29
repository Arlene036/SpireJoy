"""Let combat transfer update the encoder and optionally learn local role-neutral outcomes."""

from collections import Counter
from statistics import fmean
from unittest.mock import patch

import torch

import g89_policy
from g86_policy import Gradients, pair_loss
from g89_collect import battle_label
from g89_policy import joint
from joyrm.settled30 import credit, window

# Set before worker processes are created, in a separate process per arm.
SHARED = (
    "base.id",
    "base.pool",
    "base.small.",
    "base.sec.",
    "base.num.",
    "base.blocks.0.",
    "base.kind.",
)
TRAINABLE = (*g89_policy.PRIVATE, *SHARED)


class Transfer(g89_policy.Tutor):
    def __init__(self, net):
        with patch.object(g89_policy, "PRIVATE", TRAINABLE):
            super().__init__(net)
        n = sum(p.numel() for p in self.params)
        if not n or any(
            k.startswith(TRAINABLE) for k in ("build.", "norm.", "base.head_ooc.")
        ):
            raise ValueError("invalid combat scope")

    def learn(self, data, i):
        before = {
            k: p.detach().clone()
            for k, p in self.net.named_parameters()
            if k.startswith(SHARED)
        }
        with patch.object(g89_policy, "PRIVATE", TRAINABLE):
            stats = super().learn(data, i)
        changes = {
            k: float((p.detach() - before[k]).norm())
            for k, p in self.net.named_parameters()
            if k in before
        }
        if not changes["base.blocks.0.qkv.weight"] or not changes["base.ids.weight"]:
            raise ValueError("shared encoder not updated")
        return dict(stats, shared_delta=changes)


def observed(game, start):
    clear = battle_label(game, start)
    if not clear:
        return clear, None
    b = game["bosses"][str(start)]
    terms = credit(b, limit=window(b, True))[0]
    v = fmean(terms[t] for t in ("chain", "flow", "reuse"))
    if not 0 <= v <= 1:
        raise ValueError("unknown resource evidence")
    return clear, v


def weights(streams, counts):
    """Mass for one menu is at most one. A clear always outranks a loss."""
    total = None
    for outcomes in streams:
        counts["streams"] += 1
        if any(w is None for w, _ in outcomes):
            counts["unknown"] += 1
            continue
        if any(
            w not in (0, 1) or (w and (v is None or not 0 <= v <= 1))
            for w, v in outcomes
        ):
            raise ValueError("invalid battle evidence")
        w = torch.tensor([a for a, _ in outcomes], dtype=torch.float32)
        r = torch.tensor([b if a else 0 for a, b in outcomes], dtype=torch.float32)
        win = (w[:, None] - w[None, :]).relu()
        resource = (r[:, None] - r[None, :]).relu() * w[:, None] * w[None, :]
        counts["survival"] += int(win.any())
        counts["resource"] += int(resource.any())
        matrix = win + resource
        if matrix.any():
            total = matrix if total is None else total + matrix
    return total / total.sum() if total is not None else None


def local_examples(data):
    groups = {"combat": [], "draft": []}
    counts = {k: Counter() for k in groups}
    for _, rows in data:
        for row in rows:
            if "branches" not in row:
                continue
            family = "combat" if row["is_combat"] else "draft"
            results = []
            for branch in row["branches"]:
                trials = []
                for r in branch["streams"]:
                    x = r["next_clear"]
                    r["next_clear"] = x[0]
                    trials.append(x)
                results.append(trials)
            if family == "draft" and row["dtype"] != 10:
                continue
            start = 1 if family == "draft" else 0
            streams = list(zip(*results, strict=True))[start:]
            if len(streams) != (3 if start else 1) or len(results) != row["n_classes"]:
                raise ValueError("incomplete menu")
            c = counts[family]
            c["menus"] += 1
            w = weights(streams, c)
            if w is not None:
                c["informative"] += 1
                groups[family].append(
                    ({k: v for k, v in row.items() if k not in ("edge", "branches")}, w)
                )
    return groups, counts


class LocalGradients(Gradients):
    def zero_grad(self, set_to_none):
        self.opt.zero_grad(set_to_none=set_to_none)
        for k, (b, e, w) in self.fights.items():
            loss = pair_loss(self.net(b, e), w)
            self.history[k].append(float(loss.detach()))
            (0.08 * loss).backward()


def with_local(net, opt, data, anchor, memory, i, arm, records):
    groups, counts = local_examples(data)
    # Add both gradients before the joint update, clipping and trust-region check.
    aux = LocalGradients(net, opt, [], groups)
    stats = joint(net, aux, data, anchor, memory, i, arm, records)
    stats["local91"] = {
        f: dict(c, loss=aux.history[f][: stats["steps"]]) for f, c in counts.items()
    }
    return stats
