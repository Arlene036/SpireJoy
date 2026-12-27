"""PPO with a terminal encounter advantage for combat rows only."""

import math

import torch
from torch.nn import functional as F

from g26_model import batch
from g27_train import center
from joyrm.scratch27 import reward


def local(row, episode, baseline):
    if not row["is_combat"]:
        return 0.0
    return baseline.center(episode["hero"], episode["battles"][row["fight"]])


def pack(episodes, phase, baseline, weight):
    groups = [[], [], []]
    stats = {
        "sweeps": 0,
        "options": 0,
        "distinct": 0,
        "clear_differences": 0,
        "winning_options": 0,
        "informative": 0,
    }
    for (x, rows), (y, rows2) in zip(episodes[::2], episodes[1::2], strict=True):
        if (
            x["hero"] != y["hero"]
            or x["opening"] != y["opening"]
            or x["stream"] == y["stream"]
        ):
            raise ValueError("unpaired trajectories")
        adv = reward(x, phase) - reward(y, phase)
        stats["informative"] += int(adv != 0)
        for episode, path, v in ((x, rows, adv), (y, rows2, -adv)):
            for r in path:
                group = 2 if r["is_combat"] else 0 if "edge" in r else 1
                groups[group].append((r, v + weight * local(r, episode, baseline)))
    batches = []
    stats["routing"] = {}
    for group, entries in enumerate(groups):
        entropy, peak = 0.0, 0
        entries.sort(key=lambda pair: pair[0]["n_tok"])
        for offset in range(0, len(entries), 48):
            rows, adv = zip(*entries[offset : offset + 48], strict=True)
            b, edge, z, m = batch(rows)
            logp = F.log_softmax(z, 1)
            old = logp.exp()
            entropy += float(-(old * logp).sum())
            peak += int((old.amax(1) >= 0.995).sum())
            # Each row contributes once. For swept menus, integrate over the
            # old distribution instead of using the sampled action estimator.
            w = F.one_hot(torch.tensor([r["a"] for r in rows]), z.shape[1]).float()
            a = torch.tensor(adv, dtype=torch.float32)[:, None].expand_as(z).clone()
            for i, r in enumerate(rows):
                if "branches" in r:
                    outcomes = r["branches"]
                    q = torch.tensor(
                        [
                            reward(g, phase)
                            + (weight * g["local"] if group == 2 else 0.0)
                            for g in outcomes
                        ]
                    )
                    if group == 2:
                        stats["clear_differences"] += int(
                            len({g["local"] for g in outcomes}) > 1
                        )
                    n = len(q)
                    if n != r["n_classes"]:
                        raise ValueError("incomplete menu")
                    w[i] = old[i]
                    a[i] = 0.0
                    a[i, :n] = center(q[None, :], old[i : i + 1, :n])[0]
                    stats["sweeps"] += 1
                    stats["options"] += n
                    stats["distinct"] += int(float(q.max() - q.min()) > 1e-8)
                    stats["winning_options"] += sum(g["won"] for g in outcomes)
            batches.append(
                (
                    b,
                    edge,
                    z,
                    m,
                    logp,
                    old,
                    w,
                    a,
                    [0.3, 0.15, 0.55][group] / len(entries),
                )
            )
        stats["routing"][("draft", "other", "combat")[group]] = {
            "n": len(entries),
            "entropy": entropy,
            "peak": peak,
        }
    return batches, stats


def update(net, opt, episodes, phase, baseline, weight):
    batches, stats = pack(episodes, phase, baseline, weight)
    stats.update(maxerr=0.0, steps=0, kl=0.0)
    if not (weight or stats["informative"] or stats["distinct"]):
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
        if not math.isfinite(kl) or stats["maxerr"] > 5e-4:
            raise ValueError(("policy mismatch", stats))
        stats["kl"] = kl
        if kl > 0.012:
            break
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        stats["steps"] += 1
    return stats
