"""A bounded learned correction alongside a calibrated directed prior."""

from g6_run import graph
from g12_model import mix_logits, route
from g14_model import conditional


def mapped(b, menus):
    import torch

    mask = torch.zeros_like(b["legal"])
    targets = graph()["targets"]
    for i, k in enumerate(b["ids"]):
        offers = menus[k][1]
        mask[i, : len(offers)] = torch.tensor(
            [kind == 17 and str(v) in targets for kind, v in offers]
        )
    if (b["graph"].ne(0).any(-1) & ~mask).any():
        raise ValueError("unmapped target with active features")
    return {**b, "mapped": mask}


def signal(x):
    need = x[..., 0] * (1 + x[..., 2])
    supply = x[..., 4] * (1 + x[..., 5])
    return 0.25 * (need + supply)


def prepare(net, b, w, gate, scale, edge, gain, mixer, weight, *, reverse=False):
    r = route(net, b, w, gate, scale, edge, gain, mixer, reverse=reverse)
    return {**r, "lambda": weight} if "mixer" in r else r


def rerank(raw, mixed, mapped, x, t, weight, *, greedy=False):
    if weight < 0:
        raise ValueError("negative prior")
    supported = x.ne(0).any(-1) & mapped
    residual = 1.5 * ((mixed - raw) * t / 1.5).tanh()
    proposal = raw + supported * (residual + weight * signal(x)) / t
    return conditional(
        raw, proposal, mapped & supported.any(1, keepdim=True), greedy=greedy
    )


def project(score, raw, b, *, greedy=False):
    if "mixer" not in b:
        return score
    return rerank(
        raw,
        mix_logits(score, raw, b)[0],
        b["mapped"],
        b["graph"],
        b["temp"][:, None],
        b["lambda"],
        greedy=greedy,
    )


def predict(net, b, raw, *, greedy=False):
    from loom_net import forward

    return project(forward(net, b)[0], raw, b, greedy=greedy) if "mixer" in b else raw
