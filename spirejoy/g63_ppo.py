"""PPO plus an optional signed, uniformly weighted legal-menu log ratio."""

import math
from collections import Counter

import torch
from torch.nn import functional as F

from g26_model import batch
from g27_train import pack
from joyrm.scratch27 import reward


def weights(q):
    return (q - q.mean()) / len(q)


def prepare(episodes, phase, stats):
    menus = []
    counts = Counter()
    rows = [r for _, seq in episodes for r in seq if "branches" in r]
    for combat in (False, True):
        group = [r for r in rows if bool(r["is_combat"]) == combat]
        if not group:
            continue
        b, e, z, m = batch(group)
        old = F.log_softmax(z, 1)
        coef = torch.zeros_like(z)
        k = "combat" if combat else "draft"
        for i, r in enumerate(group):
            q = torch.tensor(
                [reward(x, phase) for x in r["branches"]], dtype=torch.float64
            )
            n = len(q)
            if n != int(m[i].sum()):
                raise ValueError("mask drift")
            w = weights(q)
            coef[i, :n] = w / len(rows)
            rare = old[i, :n].exp() < 0.01
            counts.update(
                {
                    k + "_rare": int(rare.sum()),
                    k + "_rare_positive": int((rare & (w > 1e-8)).sum()),
                    k + "_varies": int(float(q.max() - q.min()) > 1e-8),
                    k + "_win_varies": int(len({x["won"] for x in r["branches"]}) > 1),
                }
            )
        menus.append((b, e, m, old, coef))
    stats["credit"] = dict(counts)
    return menus


def update(net, opt, episodes, phase, enabled):
    batches, stats = pack(episodes, phase)
    menus = prepare(episodes, phase, stats)
    stats.update(maxerr=0.0, steps=0, kl=0.0)
    if not (stats["informative"] or stats["distinct"]):
        return stats
    for k in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for b, edge, z, m, logp, old, w, a, coef in batches:
            y = net(b, edge).masked_fill(~m, -1e7)
            if not k:
                stats["maxerr"] = max(
                    stats["maxerr"], float((y.detach() - z).abs().max())
                )
            diff = F.log_softmax(y, 1) - logp
            ratio = diff.exp()
            loss = (
                -coef * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
            )
            loss.backward()
            kl += float((-diff.detach() * old).sum()) * coef
        if enabled and menus:
            for b, e, m, old_log, coef in menus:
                new_log = F.log_softmax(net(b, e).masked_fill(~m, -1e7), 1)
                (-0.25 * (coef * (new_log - old_log).clamp(-0.2, 0.2)).sum()).backward()
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats
