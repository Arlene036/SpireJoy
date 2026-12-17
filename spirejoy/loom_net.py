"""Sparse final queries. Identical to normal attention at state and option positions."""

import torch
import torch.nn.functional as F


def last(block, x, keep, at):
    b, t, d = x.shape
    h = block.heads
    m = at.shape[1]
    places = at[..., None].expand(-1, -1, d)
    u = block.n1(x)
    w = block.qkv.weight
    q = F.linear(u.gather(1, places), w[:d]).view(b, m, h, d // h)
    k, v = F.linear(u, w[d:]).view(b, t, 2, h, d // h).unbind(2)
    a = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep
    )
    y = x.gather(1, places) + block.out(a.transpose(1, 2).reshape(b, m, d))
    u = block.n2(y)
    return y + block.w2(F.silu(block.w1(u)) * block.v(u))


def forward(model, batch):
    k = batch["route"]
    net = model.base
    block, norm, head = (
        (net.blocks[3], net.norm, net.head_combat)
        if k == 2
        else (model.build_last, model.build_norm, net.head_ooc)
    )
    h = norm(last(block, batch["x"], batch["keep"], batch["at"]))
    state = h[:, 0]
    y = F.silu(
        head.opt(h[:, 1:])
        + head.kind(net.kind(batch["kind"]))
        + head.state(state)[:, None, :]
    )
    score = model.draft_out if k == 0 else head.out
    z = score(y).squeeze(-1) / batch["temp"][:, None]
    return z.masked_fill(~batch["legal"], -1e7), state


def groups(model):
    net = model.base
    model.requires_grad_(False)
    parts = {
        "build": (model.build_last, model.build_norm, net.head_ooc),
        "draft": (model.draft_out,),
        "combat": (net.blocks[3], net.norm, net.head_combat),
    }
    for seq in parts.values():
        for module in seq:
            module.requires_grad_(True)
    for projection in (model.draft_out, net.head_combat.out, net.head_ooc.out):
        projection.bias.requires_grad_(False)
    return {
        k: [p for m in chain for p in m.parameters() if p.requires_grad]
        for k, chain in parts.items()
    }


def clipped(logp, old, action, adv):
    ratio = (logp - old).gather(1, action[:, None]).flatten().exp()
    return torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)


def terms(model, b, col):
    z, _ = forward(model, b)
    logp = F.log_softmax(z, dim=1)
    old = b["old"]
    kl = (old.exp() * (old - logp)).sum(1)
    policy = clipped(logp, old, b["action"], b["adv"][:, col])
    result = torch.stack([policy, kl], dim=-1).T @ b["weight"]
    pair = z.new_zeros(())
    if "pair" in b:
        p = b["pair"][:, col]
        diff = z[:, :, None] - z[:, None, :]
        pair = (p.abs() * F.softplus(-p.sign() * diff)).sum()
    return result, pair
