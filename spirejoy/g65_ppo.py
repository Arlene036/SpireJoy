"""PPO plus an optional signed, uniformly weighted legal-menu log ratio."""

import math

import torch
from torch.nn import functional as F

from g27_train import pack
from g31_fresh import suppress_victory
from g63_ppo import prepare


def training_rows(episodes, arm, pre):
    if arm != "win" and pre:
        episodes = suppress_victory(episodes)
    if arm == "mixed":
        return episodes
    return [
        (meta, [r for r in rows if r["dtype"] != 10 or "branches" in r])
        for meta, rows in episodes
    ]


def update(net, opt, data, arm, pre):
    phase = "win" if arm == "win" else "joint"
    episodes = training_rows(data, arm, pre)
    batches, stats = pack(episodes, phase)
    stats["observed_drafts"] = sum(r["dtype"] == 10 for _, seq in data for r in seq)
    stats["used_drafts"] = sum(r["dtype"] == 10 for _, seq in episodes for r in seq)
    stats["reward"] = "W" if phase == "win" else ("J/2" if pre else "(J+W)/2")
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
        if menus:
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
