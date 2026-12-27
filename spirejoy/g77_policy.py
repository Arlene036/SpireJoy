"""Paired terminal PPO with optional on-policy combat search distillation."""

import math

import torch
from torch.nn import functional as F

from g27_train import pack
from g63_ppo import prepare
from g65_ppo import training_rows
from g67_train import limit
from g69_policy import anchor_loss, policy
from g72_policy import draft_kl
from g73_policy import draft_terms
from g76_policy import focus

WEIGHT = {"light": 0.1, "full": 1.0}


def imitate(raw, offset, legal):
    """Target has no network term. Student has no search term."""
    target = F.softmax(offset.detach().masked_fill(~legal, -1e7), dim=1)
    logp = F.log_softmax(raw.masked_fill(~legal, -1e7), dim=1)
    return F.kl_div(logp, target, reduction="none").sum(1)


def step(net, opt, data, arm, style, anchor, variant, weight):
    _, summary = focus(data)
    if summary["pairs"] != 4:
        raise ValueError("boss budget")
    stats77 = {"weight": weight, "count": 0, "divergence": 0.0}
    phase = "win" if arm == "win" else "joint"
    episodes = training_rows(data, arm, False)
    batches, stats = pack(episodes, phase)
    stats["observed_drafts"] = sum(r["dtype"] == 10 for _, seq in data for r in seq)
    stats["used_drafts"] = sum(r["dtype"] == 10 for _, seq in episodes for r in seq)
    stats["reward"] = "W" if phase == "win" else "(J+W)/2"
    stats.update(gate_kl=0.0, rank_kl=0.0)
    menus = prepare(episodes, phase, stats)
    extra = draft_terms(episodes, variant, stats)
    kept = [x for x in menus if x[0].is_combat.all()]
    stats.update(
        maxerr=0.0, steps=0, kl=0.0, anchor=0.0, auxiliary=sum(len(x[2]) for x in kept)
    )
    stats["boss76"] = {**summary, "enabled": False}
    stats["distill"] = stats77
    if not (stats["informative"] or stats["distinct"]):
        return stats
    refs = {}
    for k in range(2):
        opt.zero_grad(set_to_none=True)
        kl = 0.0
        for j, (b, edge, z, m, logp, old, w, a, coef) in enumerate(batches):
            joint, raw = policy(net, b, edge, style)
            y = joint.masked_fill(~m, -1e7)
            if not k:
                stats["maxerr"] = max(
                    stats["maxerr"], float((y.detach() - z).abs().max())
                )
            diff = F.log_softmax(y, 1) - logp
            ratio = diff.exp()
            loss = (
                -coef * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
            )
            combat = bool(b.is_combat.all())
            draft = bool((b.dtype == 10).all()) and not combat
            if draft:
                if not k:
                    with torch.no_grad():
                        refs[j] = policy(anchor, b, edge, style)[0]
                gate, rank = draft_kl(joint, refs[j], m, b.cls_kind == 17)
                if not k:
                    stats["gate_kl"] += coef * float(gate.detach().sum()) / 0.30
                    stats["rank_kl"] += coef * float(rank.detach().sum()) / 0.30
                loss = loss + coef * 0.10 * (gate + rank).sum()
            if combat:
                teach = imitate(raw, edge[..., 0], m)
                loss = loss + weight * coef * teach.sum()
                if not k:
                    stats77["count"] += len(teach)
                    stats77["divergence"] += float(teach.detach().sum())
                excess = limit(raw, m, 4.0).sum()
                if not k:
                    stats["combat_excess"] = stats.get(
                        "combat_excess", 0
                    ) + coef * float(excess.detach())
                loss = loss + 0.01 * coef * excess
            elif not draft:
                if (b.dtype == 10).any():
                    raise ValueError("mixed action family")
                if not k:
                    with torch.no_grad():
                        refs[j] = anchor(b, edge)
                drift = anchor_loss(y, refs[j], m)
                loss = loss + 0.05 * coef * drift
                if not k:
                    stats["anchor"] += coef * float(drift.detach()) / 0.15
            loss.backward()
            kl += float((-diff.detach() * old).sum()) * coef
        for b, e, m, old_log, coef in kept:
            new_log = F.log_softmax(net(b, e).masked_fill(~m, -1e7), 1)
            (-0.25 * (coef * (new_log - old_log).clamp(-0.2, 0.2)).sum()).backward()
        if extra is not None and variant != "mean":
            b, e, m, old_log, coef = extra
            projected, _ = policy(net, b, e, style)
            diff = F.log_softmax(projected.masked_fill(~m, -1e7), 1) - old_log
            if not k and diff.detach().abs().max() > 5e-4:
                raise ValueError("different auxiliary probabilities")
            (-0.30 * 0.25 * (coef * diff.clamp(-0.2, 0.2)).sum()).backward()
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats
