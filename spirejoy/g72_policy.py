"""Exact chain-rule drift penalties on reward cards, separate from combat spread."""

import math

import torch
from torch.nn import functional as F

from g27_train import pack
from g63_ppo import prepare
from g65_ppo import training_rows
from g67_train import limit
from g69_policy import anchor_loss, policy
from g72_play import KEYS


def draft_kl(current, ref, mask, card):
    """KL(ref || current) = coarse KL + reference take mass * conditional KL."""
    card = mask & card

    def parts(z):
        z = z.masked_fill(~mask, -1e7)
        zc = z.masked_fill(~card, -1e7)
        agg = torch.cat(
            [z.masked_fill(card, -1e7), zc.logsumexp(1, keepdim=True)], dim=1
        )
        return F.log_softmax(agg, 1), F.log_softmax(zc, 1)

    a, x = parts(ref.detach())
    b, y = parts(current)
    gate = (a.exp() * (a - b)).sum(dim=1)
    rank = a[:, -1].exp() * (x.exp() * (x - y)).sum(dim=1)
    return gate, rank


def charge(gate, rank, variant):
    if variant not in KEYS or variant == "spread":
        raise ValueError("not a split variant")
    return 0.10 * (
        (gate if variant not in ("free", "rank") else 0.0 * gate)
        + (rank if variant not in ("free", "gate") else 0.0 * rank)
    )


def returns(data, variant):
    if variant not in KEYS:
        raise ValueError(variant)
    if variant != "bridge":
        return data

    def adapt(v):
        # Existing joint packer takes half of (joy + won). Preserve won for counters.
        return {**v, "joy": v["joy"] + 0.25 * v["acts"] - 0.5 * v["won"]}

    return [
        (
            adapt(meta),
            [
                {**r, "branches": [adapt(v) for v in r["branches"]]}
                if "branches" in r
                else r
                for r in seq
            ],
        )
        for meta, seq in data
    ]


def step(net, opt, data, arm, style, anchor, variant):
    phase = "win" if arm == "win" else "joint"
    episodes = training_rows(returns(data, variant), arm, False)
    batches, stats = pack(episodes, phase)
    stats["observed_drafts"] = sum(r["dtype"] == 10 for _, seq in data for r in seq)
    stats["used_drafts"] = sum(r["dtype"] == 10 for _, seq in episodes for r in seq)
    stats["reward"] = "W" if phase == "win" else "(J+W)/2"
    stats.update(gate_kl=0.0, rank_kl=0.0)
    menus = prepare(episodes, phase, stats)
    kept = [x for x in menus if x[0].is_combat.all()]
    stats.update(
        maxerr=0.0, steps=0, kl=0.0, anchor=0.0, auxiliary=sum(len(x[2]) for x in kept)
    )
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
                if variant != "spread":
                    loss = loss + coef * charge(gate, rank, variant).sum()
            if combat or (draft and variant == "spread"):
                key = "combat_excess" if combat else "draft_excess"
                excess = limit(raw, m, 4.0 if combat else 2.0).sum()
                if not k:
                    stats[key] = stats.get(key, 0.0) + coef * float(excess.detach())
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
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats
