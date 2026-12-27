"""Paired replications for each reward option and a bounded ranking term."""

import math

import torch
from torch.nn import functional as F

from g26_model import batch
from g27_train import pack
from g63_ppo import prepare
from g65_ppo import training_rows
from g67_train import limit
from g69_policy import anchor_loss, policy
from g72_policy import draft_kl
from g73_play import KEYS
from joyrm.scratch27 import reward


def value(x, variant):
    if variant not in KEYS:
        raise ValueError(variant)
    if variant == "future":
        return (2 * x["joy"] + x["won"] + x["local"]) / 4
    return reward(x, "win" if variant == "win" else "joint")


def returns(data, variant):
    if variant != "future":
        return data

    def adapt(x):
        # Packer uses (joy + won)/2. Do not alter the terminal logs.
        return {**x, "joy": 2 * value(x, variant) - x["won"]}

    return [
        (
            m,
            [
                {**r, "branches": [adapt(x) for x in r["branches"]]}
                if "branches" in r
                else r
                for r in rows
            ],
        )
        for m, rows in data
    ]


def pair_weights(y, variant):
    if y.ndim != 2 or y.shape[0] != 2 or y.shape[1] < 2 or not torch.isfinite(y).all():
        raise ValueError("expected two complete paired returns")
    d = y[:, :, None] - y[:, None, :]
    a, b = d.unbind()
    common = torch.where(a * b > 0, a.sign() * torch.minimum(a.abs(), b.abs()), 0.0)
    margin = d.mean(0) if variant == "all" else common
    weights = margin.sum(1) / y.shape[1] ** 2
    return weights if variant != "mean" else torch.zeros_like(weights), common


def draft_terms(episodes, variant, stats):
    rows = [r for _, seq in episodes for r in seq if r["dtype"] == 10]
    if not rows:
        return None
    b, e, z, m = batch(rows)
    old = F.log_softmax(z, 1)
    co = torch.zeros_like(z)
    summary = {
        "pairs": 0,
        "consistent": 0,
        "rare": 0,
        "rare_positive": 0,
        "ppo_abs": 0.0,
        "ppo_rare": 0.0,
        "aux_abs": 0.0,
        "aux_rare": 0.0,
    }
    for i, r in enumerate(rows):
        outcomes = r["branches"]
        n = len(outcomes)
        y = torch.tensor(
            [[value(x, variant) for x in v["streams"]] for v in outcomes],
            dtype=torch.float64,
        ).T
        if n != int(m[i].sum()):
            raise ValueError("missing draft option")
        w, common = pair_weights(y, variant)
        co[i, :n] = w
        p = old[i, :n].exp().double()
        p = p / p.sum()
        q = y.mean(0)
        pg = p * (q - p @ q)
        rare = p < 0.01
        summary["pairs"] += n * (n - 1) // 2
        summary["consistent"] += int((common.abs() > 1e-8).sum()) // 2
        summary["rare"] += int(rare.sum())
        summary["rare_positive"] += int((rare & (w > 1e-8)).sum())
        for key, x in (("ppo", pg), ("aux", 0.25 * w)):
            summary[key + "_abs"] += float(x.abs().sum())
            summary[key + "_rare"] += float(x[rare].abs().sum())
    stats["paired_draft"] = summary
    return b, e, m, old, co / len(rows)


def step(net, opt, data, arm, style, anchor, variant):
    phase = "win" if arm == "win" else "joint"
    episodes = training_rows(returns(data, variant), arm, False)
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
