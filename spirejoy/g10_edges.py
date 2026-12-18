"""Directed mean messages between visible held cards and offered cards."""

from g6_run import graph
from g8_fit import apply
from g9_collect import BASE, ROLES, TRAIN, read
from v9_data import decode


def connected(a, b):
    return any(b in group for group in graph()["sources"].get(a, ()))


def bind(net, parts, raw, menus):
    import torch

    from v8_model import pack

    names = graph()["targets"]
    with torch.no_grad():
        for b in parts:
            if b["route"]:
                continue
            batch = pack([raw[k] for k in b["ids"]])
            m = net.base
            x = m.embed(
                batch.cat,
                batch.cont,
                batch.sec,
                batch.pool_t,
                batch.pool_ok,
                batch.pool_cnt,
            )
            valid = ~batch.pad
            for block in m.blocks[:2]:
                x = block(x, valid[:, None, None, :])
            h = torch.zeros_like(b["x"])
            h[b["keep"][:, 0, 0]] = x[valid]
            # Check visibility, ordering and numerical parity against the PPO cache.
            ok = b["keep"][:, 0, 0]
            torch.testing.assert_close(
                m.blocks[2](h, b["keep"])[ok], b["x"][ok], atol=1e-4, rtol=1e-5
            )
            links = torch.zeros(len(h), 2, b["legal"].size(1), h.size(1))
            for i, k in enumerate(b["ids"]):
                deck, offers, _ = menus[k]
                n = len(offers)
                if not torch.equal(batch.cls_pos[i, :n], b["at"][i, 1 : n + 1]):
                    raise ValueError("action token mismatch")
                tokens = zip(
                    batch.sec[i, valid[i]].tolist(),
                    batch.cat[i, valid[i], 17].tolist(),
                    strict=True,
                )
                for t, (section, vid) in enumerate(tokens):
                    own = names.get(str(vid))
                    if section != 29 or not own or own not in deck:
                        continue
                    for j, (kind, c) in enumerate(offers):
                        target = names.get(str(c))
                        if kind == 17 and target:
                            links[i, 0, j, t] = connected(own, target)
                            links[i, 1, j, t] = connected(target, own)
            if (links.any(-1).any(1) & ~b["graph"].any(-1)).any():
                raise ValueError("edge outside the mapped graph")
            links /= links.sum(-1, keepdim=True).clamp_min(1)
            b["h2"] = h
            b["neighbors"] = links @ (h / rms(h))[:, None]
            b["adjacent"] = links.any(-1)


def training(net, data):
    raw, menus = {}, {}
    for s in TRAIN:
        for j, role in enumerate(ROLES):
            path = BASE / f"{role}-{s}.gz"
            g = read(path)[0]
            for (act, _, opts, _, i), q in zip(g["picks"], g["kg"], strict=True):
                menus[(j, s), i] = q[1], opts, act
            for r in decode(path.with_suffix(".bin")):
                if r["dtype"] == 10:
                    raw[(j, s), r["index"]] = r
    bind(net, data[0], raw, menus)


def rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def adapt(net, b, w, gate, scale, edge, gain, reverse=False):
    if b["route"] or not scale:
        return b
    if gain:
        pos = b["at"][:, 1:, None].expand(-1, -1, 256)
        h = b["h2"]
        own = h.gather(1, pos)
        norm = rms(own)
        v = b["neighbors"]
        if reverse:
            v = v.flip(1)
        msg = (v * (edge[:2, None, :] + edge[2:, None, :] * (own / norm)[:, None])).sum(
            1
        )
        z = h.scatter_add(1, pos, norm * gain * msg)
        b = {**b, "x": net.base.blocks[2](z, b["keep"])}
    return apply(b, w, gate, scale)
