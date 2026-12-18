"""Separate the decision to accept an offer from the conditional card distribution."""

from g12_model import mix_logits, route


def conditional(raw, scores, active, strength=1.0, *, greedy=False):
    """Inputs include temperature. Keep total probability of the mapped cards fixed.

    Training preserves their log partition, before uniform exploration. Greedy
    decoding takes the T -> 0 limit of that operation and preserves their max.
    Unknowns, padding and skip use the original score.
    """
    import torch

    if strength < 0:
        raise ValueError("negative conditional gain")
    proposed = raw + strength * (scores - raw)
    # torch.logsumexp([-inf,...]) has an undefined derivative on empty rows.
    mask = active | ~active.any(1, keepdim=True)

    def mass(x):
        z = x.masked_fill(~mask, float("-inf"))
        return z.amax(1, keepdim=True) if greedy else z.logsumexp(1, keepdim=True)

    return torch.where(active, mass(raw) + (proposed - mass(proposed)), raw)


def prepare(net, b, w, gate, scale, edge, gain, mixer, strength, *, reverse=False):
    r = route(net, b, w, gate, scale, edge, gain, mixer, reverse=reverse)
    if "mixer" in r and strength is not None:
        return {**r, "conditional": strength}
    return r


def project(score, raw, b, *, greedy=False):
    if "mixer" not in b:
        return score
    mixed = mix_logits(score, raw, b)[0]
    if "conditional" not in b:
        return mixed
    active = b["legal"] & (b["kind"] == 17) & b["graph"].ne(0).any(-1)
    return conditional(raw, mixed, active, b["conditional"], greedy=greedy)


def predict(net, b, raw, *, greedy=False):
    from loom_net import forward

    return project(forward(net, b)[0], raw, b, greedy=greedy) if "mixer" in b else raw
