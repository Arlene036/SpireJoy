"""Shared score mixer. Both paths see the same visible entities and legal options."""

from g10_edges import adapt

WIDTH = 22


def combine(raw, routed, x, legal, mixer):
    """Inputs are in untempered logit units. The gate sees no card ID or chosen action."""
    import torch

    top = raw.masked_fill(~legal, float("-inf")).amax(dim=1, keepdim=True)
    deficit = (top - raw).clamp(0.0, 10.0)
    delta = routed - raw
    mean = (x * legal.unsqueeze(-1)).sum(1, keepdim=True) / legal.sum(1)[:, None, None]
    signal = torch.cat(
        [
            x,
            x - mean,
            (deficit / 10.0).unsqueeze(-1),
            (delta / 3.0).tanh().unsqueeze(-1),
        ],
        dim=-1,
    )
    active = x.ne(0).any(-1) & legal
    a = (signal @ mixer.T).tanh() * active.unsqueeze(-1)
    factor = a[:, :, 0]
    credit = 0.8 * a[:, :, 1]
    return routed + delta * factor + deficit * credit, factor, credit


def route(net, b, w, gate, scale, edge, gain, mixer, *, reverse=False):
    """Build graph inputs only for draft. Temperature and exploration are applied downstream."""
    if b["route"] or not scale:
        return b
    r = adapt(net, b, w, gate, scale, edge, gain, reverse)
    if mixer is None:
        return r
    return {**r, "plain": b, "mixer": mixer}


def logits(net, b, base=None):
    from loom_net import forward

    routed = forward(net, b)[0]
    if "mixer" not in b:
        return routed, None
    if base is None:
        base = forward(net, b["plain"])[0]
    return mix_logits(routed, base, b)


def mix_logits(z, raw, b):
    t = b["temp"][:, None]
    result, a, c = combine(raw * t, z * t, b["graph"], b["legal"], b["mixer"])
    return (result / t).masked_fill(~b["legal"], -1e7), (a, c)


def predict(pair, net, w, gate, scale, edge, gain, mixer, *, reverse=False):
    import torch

    parts, ix = pair
    rows = [None] * len(ix)
    with torch.no_grad():
        for b in parts:
            batch = route(net, b, w, gate, scale, edge, gain, mixer, reverse=reverse)
            z, _ = logits(net, batch)
            z = z * b["temp"][:, None]
            for j, t, n in zip(b["ids"], z, b["legal"].sum(1), strict=True):
                rows[j] = t[: int(n)].numpy()
    return rows
