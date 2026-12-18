"""Measure where simulated comparisons spend their gradient. No human labels."""

from g8_fit import explore
from g12_model import logits


def initialize(net, draft, prepare, local):
    """Freeze pre-exploration scores on both paths. Mix only for weighting pairs."""
    import torch

    from loom_net import forward

    normalizer = mass = original = 0.0
    roots = count = 0
    with torch.no_grad():
        for b in draft:
            plain = forward(net, b)[0]
            full = logits(net, prepare(b), plain)[0]
            b["initial"] = (full, plain)
            # Tied outcomes still belong to the intervention audit.
            if b["pref"] is None:
                continue
            p = explore(full, b).exp()
            if not torch.allclose(p, b["old"].exp(), atol=0.001, rtol=0.003):
                raise ValueError("pair weighting does not match sampler")
            # A comparison touching the parent's top option can affect its ranking.
            ids = torch.arange(p.shape[1])[None] == full.argmax(1)[:, None]
            relevant = ids[:, :, None] | ids[:, None, :]
            weight = b["pref"]
            roots += int(weight.sum((1, 2)).gt(0).sum())
            count += int(weight.gt(0).sum())
            original += float(weight[relevant].sum())
            if local:
                weight = weight * (p[:, :, None] + p[:, None, :])
            b["rank_weight"] = weight
            mass += float(weight[relevant].sum())
            normalizer += float(weight.sum())
    if not normalizer > 0:
        raise ValueError("empty training comparisons")
    for b in draft:
        if "rank_weight" in b:
            b["rank_weight"] = b["rank_weight"] / normalizer
    return {
        "informative": roots,
        "comparisons": count,
        "old_top": original,
        "new_top": mass / normalizer,
    }


def objective(z, initial, weight, local):
    from torch.nn.functional import softplus

    score = z - initial if local else z
    return (weight * softplus(score[:, None, :] - score[:, :, None])).sum()


def fork(net, draft, prepare, local, coefficient, train):
    import torch

    from loom_net import forward

    total = 0.0
    with torch.set_grad_enabled(train):
        for b in draft:
            if b["pref"] is None:
                continue
            plain = forward(net, b)[0]
            full = logits(net, prepare(b), plain)[0]
            term = 0.5 * sum(
                objective(z, ref, b["rank_weight"], local)
                for z, ref in zip((full, plain), b["initial"], strict=True)
            )
            if train:
                (coefficient * term).backward()
            total += float(term.detach())
    return total


def gradients(params):
    import torch

    return torch.cat([p.grad.detach().flatten() for p in params])


def contrast(before, after):
    import torch.nn.functional as F

    part = after - before
    return {
        "ppo_kl": float(before.norm()),
        "ranking": float(part.norm()),
        "cosine": float(F.cosine_similarity(before, part, dim=0)),
    }


def ablate(net, draft, prepare, pairs, scale):
    """Same training inputs and weights. Compare argmax, TV and mean training outcomes."""
    from collections import Counter

    import torch

    from loom_net import forward

    by_role = [Counter(), Counter()]
    with torch.no_grad():
        for b in draft:
            plain = forward(net, b)[0]
            full = logits(net, prepare(b), plain)[0]
            double = logits(net, prepare(b, trial=scale * 2, multiplier=2), plain)[0]
            f, q, d = [x.argmax(1) for x in (full, plain, double)]
            tv = 0.5 * (explore(full, b).exp() - explore(plain, b).exp()).abs().sum(1)
            for i, idx in enumerate(b["ids"]):
                counts = by_role[idx[0][0]]
                counts.update(
                    menus=1,
                    changed=int(f[i] != q[i]),
                    double_changed=int(d[i] != f[i]),
                    double_off=int(d[i] != q[i]),
                    tv_sum=float(tv[i]),
                )
                if idx not in pairs:
                    continue
                init = int(b["initial"][0][i].argmax())
                y = pairs[idx]
                counts.update(forks=1, moved=int(init != f[i]))
                for name, choice in (
                    ("parent", init),
                    ("on", int(f[i])),
                    ("off", int(q[i])),
                    ("double", int(d[i])),
                ):
                    counts.update(
                        {
                            name + "_win_sum": float(y[choice, 0]),
                            name + "_reward_sum": float(y[choice, 1]),
                        }
                    )
    return by_role
