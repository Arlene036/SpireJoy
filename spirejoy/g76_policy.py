"""Add local clipped battle credit only at diverse boss resets."""

import math
from collections import Counter

import torch
from torch.nn import functional as F

from g27_train import pack
from g63_ppo import prepare
from g65_ppo import training_rows
from g67_train import limit
from g69_policy import anchor_loss, policy
from g72_policy import draft_kl
from g73_policy import draft_terms


def focus(data):
    """Select only the suffix within each of the four designated boss pairs."""
    subset = []
    counts = Counter()
    for left, right in zip(data[::2], data[1::2], strict=True):
        a, b = left[0], right[0]
        if any(a[k] != b[k] for k in ("opening", "hero", "kind")):
            raise ValueError("different starts")
        if a["kind"] not in ("entry", "fight"):
            continue
        counts["pairs"] += 1
        counts["contrast"] += int(a["clear"] != b["clear"])
        counts["won"] += a["clear"] + b["clear"]
        for meta, rows in (left, right):
            suffix = []
            for r in rows:
                if not r.get("boss76"):
                    continue
                if not r["is_combat"]:
                    raise ValueError("not a battle action")
                if "branches" in r:
                    values = r["arm_clear"]
                    if len(values) != r["n_classes"] or values[r["a"]] != meta["clear"]:
                        raise ValueError("invalid intervention")
                    counts["forks"] += 1
                    counts["alternatives"] += len(values)
                    counts["varies"] += int(len(set(values)) > 1)
                    r = {**r, "branches": [{"won": x, "joy": 0.0} for x in values]}
                suffix.append(r)
            if not suffix:
                raise ValueError("missing boss")
            counts["decisions"] += len(suffix)
            subset.append(({**meta, "won": meta["clear"]}, suffix))
    if counts["pairs"] != counts["forks"]:
        raise ValueError("wrong fork count")
    return subset, dict(counts)


def step(net, opt, data, arm, style, anchor, variant, local):
    focus_rows, summary = focus(data)
    if summary["pairs"] != 4:
        raise ValueError("boss budget")
    aux, audit = pack(focus_rows, "win")
    active = local and (audit["informative"] or audit["distinct"])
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
    stats["boss76"] = {**summary, "enabled": local}
    if not (stats["informative"] or stats["distinct"] or active):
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
        if active:
            for b, e, z, m, logp, old, w, a, coef in aux:
                logits = net(b, e).masked_fill(~m, -1e7)
                if not k and (logits.detach() - z).abs().max() > 5e-4:
                    raise ValueError("boss policy mismatch")
                ratio = (F.log_softmax(logits, 1) - logp).exp()
                loss = (
                    -coef
                    * (w * torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)).sum()
                )
                loss.backward()
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats
