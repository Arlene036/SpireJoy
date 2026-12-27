"""First stage only. Limit early saturation without a preferred action."""

import math

import torch
from torch.nn import functional as F

from g27_train import pack
from g63_ppo import prepare
from g65_ppo import training_rows
from g67_train import limit


def spread(raw, mask):
    return limit(raw, mask, 1.5)


def step(net, opt, data, arm, regularize=True):
    phase = "win" if arm == "win" else "joint"
    episodes = training_rows(data, arm, True)
    batches, stats = pack(episodes, phase)
    stats["observed_drafts"] = sum(r["dtype"] == 10 for _, seq in data for r in seq)
    stats["used_drafts"] = sum(r["dtype"] == 10 for _, seq in episodes for r in seq)
    stats["reward"] = "W" if phase == "win" else "J/2"
    # Construct first, filter later. This preserves the combat scale exactly.
    menus = prepare(episodes, phase, stats)
    kept = [x for x in menus if x[0].is_combat.all()]
    stats["excess"] = 0.0
    stats.update(maxerr=0.0, steps=0, kl=0.0, auxiliary=sum(len(x[2]) for x in kept))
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
            if regularize and (b.dtype == 10).any():
                draft = b.dtype == 10
                raw = net(b, torch.zeros_like(edge))
                excess = spread(raw[draft], m[draft]).sum()
                loss = loss + 0.03 * coef * excess
                if not k:
                    stats["excess"] += coef * float(excess.detach())
            loss.backward()
            kl += float((-diff.detach() * old).sum()) * coef
        for b, e, m, old_log, coef in kept:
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
