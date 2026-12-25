"""Train-only auxiliary readouts. Only visible representations enter the predictor.

One directional role distribution per endpoint, then seven observed outcomes.
Neither labels nor the auxiliary head are used by the greedy actor or reward model.
"""

from itertools import groupby

import numpy as np

from g6_run import graph
from g15_probe import inputs
from g18_typed import vocabulary
from g20_data import SOURCES, TASKS, decode, load

TRAINING = ("first", "second")
WIDTH = 32
STEPS = 36
SEED = 2073
EVENT_SCALE = 5.0
AUX_RATIO = 0.50


def structure(which):
    """Reconstruct precisely the same public state as in the forced rollout."""
    meta = []
    menus = []
    context = []
    for shard in which:
        folder = SOURCES[shard][1]
        for (h, s), block in groupby(load(shard), lambda v: (v[0], v[1])):
            rows = list(block)
            idx = {r[2] for r in rows}
            frames = {
                r["index"]: r
                for r in decode(folder / f"{h}-{s}.bin")
                if r["index"] in idx
            }
            for _, _, i, act, opts, held, links in rows:
                if not links:
                    continue
                r = frames[i]
                # Do not retain backing buffers for entire episodes.
                r = {
                    k: v.copy() if isinstance(v, np.ndarray) else v
                    for k, v in r.items()
                }
                meta.append(
                    ({**r, "opts": opts, "act": act}, np.zeros_like(r["logits"]))
                )
                menus.append((held, opts, act))
                context.append((h, s, i, links))
    batches, _ = inputs(meta, menus)
    return batches, context


def semantics(rows, codes, width):
    # Last class = no observed group on this direction of the known pair.
    y = np.zeros((len(rows), 2, width + 1), np.float32)
    for i, p in enumerate(rows):
        for j, groups in enumerate(p[4:6]):
            labels = sorted({codes[k] for k in groups}) or [width]
            y[i, j, labels] = 1 / len(labels)
    return y


def chunks(dataset, arm):
    import torch

    batches, context = dataset
    links, codes, roles = vocabulary(graph())
    if arm == "shuffle":
        codes = np.random.default_rng(SEED).permutation(codes)
    elif arm == "plain":
        codes = np.zeros_like(codes)
    elif arm != "typed":
        raise ValueError(arm)
    result = []
    for b in batches:
        menus, choices, held, rows, keys = [], [], [], [], []
        for t, j in enumerate(b["ids"]):
            h, s, i, pairs = context[j]
            for p in pairs:
                a, x, y, places, ab, ba, _ = p
                if ab != links.get((x, y), []) or ba != links.get((y, x), []):
                    raise ValueError("edge vocabulary changed")
                if (
                    not places
                    or not b["mapped"][t, a]
                    or not b["keep"][t, 0, 0, places].all()
                ):
                    raise ValueError("missing pair tokens")
                menus.append(t)
                choices.append(a)
                held.append(places)
                rows.append(p)
                keys.append((h, s, i, a, x, y))
        idx = torch.tensor(menus, dtype=torch.long)
        positions = torch.tensor(choices, dtype=torch.long)
        avg = torch.zeros((len(rows), b["x"].shape[1]))
        for j, places in enumerate(held):
            avg[j, places] = 1 / len(places)
        mass = torch.tensor([len(r[6]) for r in rows], dtype=torch.float32)
        means = torch.tensor(
            np.array(
                [np.mean(r[6], 0) if r[6] else np.zeros(len(TASKS)) for r in rows]
            ),
            dtype=torch.float32,
        )
        tag = torch.from_numpy(semantics(rows, codes, len(roles)))
        result.append(
            (
                b,
                {
                    "row": idx,
                    "choice": positions,
                    "held": avg,
                    "role": tag,
                    "mask": mass,
                    "y": means,
                },
                keys,
            )
        )
    return result


def head():
    import torch
    from torch import nn

    _, _, types = vocabulary(graph())

    class PairHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.encode = nn.Linear(256, WIDTH)
            self.events = nn.Linear(3 * WIDTH, len(TASKS))
            self.roles = nn.Linear(3 * WIDTH, 2 * (1 + len(types)))

        def forward(self, u, v):
            x, y = self.encode(u).tanh(), self.encode(v).tanh()
            joined = torch.cat((x, y, x * y), dim=1)
            return self.events(joined), self.roles(joined).view(-1, 2, 1 + len(types))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        return PairHead()


def features(net, b, p):
    import torch
    import torch.nn.functional as F

    # Identical to the production block at candidate queries. Extra held
    # positions are evaluated only here. Collapse multiple upgrade variants.
    z = net.build_norm(net.build_last(b["x"], b["keep"]))
    q = p["row"]
    idx = b["at"][q, p["choice"] + 1]
    v = torch.bmm(p["held"][:, None], z[q]).squeeze(1)
    return tuple(F.layer_norm(s, (256,)) for s in (z[q, idx], v))


def objective(logits, p, total):
    import torch.nn.functional as F

    ev, role = logits
    event = (
        F.binary_cross_entropy_with_logits(ev, p["y"], reduction="none").mean(-1)
        * p["mask"]
    ).sum() / total[0]
    kind = -(F.log_softmax(role, dim=-1) * p["role"]).sum() / (2 * total[1])
    return event, kind


def counts(samples):
    return (
        sum(int(p["mask"].sum()) for _, p, _ in samples),
        sum(len(keys) for _, _, keys in samples),
    )


def prefit(net, data):
    import torch

    aux = head()
    opt = torch.optim.AdamW(aux.parameters(), lr=0.004, weight_decay=0.02)
    total = counts(data)
    with torch.no_grad():
        frozen = [features(net, b, p) for b, p, _ in data]
        u, v = [torch.cat(xs) for xs in zip(*frozen, strict=True)]
        target = {
            k: torch.cat([p[k] for _, p, _ in data]) for k in ("mask", "role", "y")
        }
        rate = (target["mask"][:, None] * target["y"]).sum(0) / total[0]
        aux.events.bias.copy_(torch.logit(rate, eps=0.001))
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        a, c = objective(aux(u, v), target, total)
        (EVENT_SCALE * a + c).backward()
        opt.step()
    return aux.requires_grad_(False)


def balance(groups, before):
    """Cap the contribution per affected parameter group in the raw gradient."""
    import torch

    info = {}
    for k, params in groups.items():
        vec = [
            (p.grad, before[p]) for p in params if p.grad is not None and p in before
        ]
        if not vec:
            continue
        base = torch.cat([v.flatten() for _, v in vec])
        delta = torch.cat([(u - v).flatten() for u, v in vec])
        n, m = base.norm().item(), delta.norm().item()
        factor = min(1.0, AUX_RATIO * n / max(m, 1e-12))
        info[k] = {
            "original": n,
            "aux": m,
            "factor": factor,
            "cosine": float(base @ delta) / max(n * m, 1e-12),
        }
        for u, v in vec:
            u.copy_(v + factor * (u - v))
    return info


def backward(net, route, aux, data, groups, train):
    import torch

    total = counts(data)
    before = {
        p: p.grad.clone()
        for group in groups.values()
        for p in group
        if p.grad is not None
    }
    ev = role = 0.0
    with torch.set_grad_enabled(train):
        for b, p, _ in data:
            a, c = objective(aux(*features(net, route(b), p)), p, total)
            if train:
                (EVENT_SCALE * a + c).backward()
            ev += a.item()
            role += c.item()
    return {
        "events": ev,
        "roles": role,
        "grad": balance(groups, before) if train else {},
    }
