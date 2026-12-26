"""Matched training. Compare a detached probe, a shared forecast and action shaping."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from g26_eval import HEROES, encode
from g26_model import batch
from g26_train import checkpoint
from g49_train import cycle
from g52_train import soft, valid
from g53_audit import load
from g53_play import validated
from g55_bank import BASE, FIELDS, rows
from v8_collect import digest

MODES = ("terminal", "predict", "joint", "open")
STEPS = 320
PER_HERO = 10
TEMPERATURE = 0.03
SEED = 551024


def manifest():
    return {
        "train": digest(BASE / "train/complete.json"),
        "parent": validated("edge"),
        "code": {
            k: digest(Path(k))
            for k in (
                "g55_bank.py",
                "g55_suite.py",
                "g55_train.py",
                "g52_ppo.py",
                "g39_model.py",
                "g53_audit.py",
                "GRAPH55_PLAN.md",
            )
        },
    }


def usable(r):
    return bool(r["is_combat"]) or valid(r["cls_kind"])


def score(q, shaped):
    t = (q[..., 0] + q[..., 1]) / 2
    if not shaped:
        return t
    return t + 0.20 * (q[..., 2] + q[..., 3] + q[..., 4] + 2 * q[..., 5]) / 5


def targets(r, mode):
    if mode not in MODES:
        raise ValueError("unknown objective")
    v = r["returns"].mean(0)
    q = score(v, mode in ("joint", "open"))
    prior = 0.0 if mode == "open" and r["is_combat"] else r["logits"].astype(float)
    y = soft(prior + (q - q.max()) / TEMPERATURE)
    if r["is_combat"]:
        y = 0.65 * y + 0.35 * soft(r["local"] / 18)
    return y, v[:, 2:]


def center(x, mask):
    weights = mask.unsqueeze(-1)
    return x - (x * weights).sum(1, keepdim=True) / weights.sum(1, keepdim=True)


class Forecast(nn.Module):
    """One training-only shared readout on the exact tensors used by the actor."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, len(FIELDS) - 2)
        )

    def forward(self, actor, b, e, detach=False):
        saved = []
        head = actor.base.head_combat if b.is_combat.all() else actor.base.head_ooc
        handle = head.register_forward_pre_hook(lambda _, args: saved.append(args))
        try:
            z = actor(b, e)
        finally:
            handle.remove()
        (inputs,) = saved
        option, state, kind = inputs
        features = torch.cat(
            (option, state[:, None, :].expand_as(option), kind), dim=-1
        )
        return z, self.mlp(features.detach() if detach else features)


def pad(items, key):
    return torch.nn.utils.rnn.pad_sequence([r[key] for r in items], batch_first=True)


def step(actor, probe, items, mode):
    b, e, _, m = batch(items)
    z, u = probe(actor, b, e, detach=mode == "terminal")
    policy = F.cross_entropy(z.masked_fill(~m, -1e7), pad(items, "y"))
    goal = pad(items, "future")
    bce = F.binary_cross_entropy_with_logits(u, goal, reduction="none")
    delta = center(u.sigmoid() - goal, m)
    # Equal weight per menu, irrespective of legal action count.
    pred = ((bce + 2 * delta.square()).mean(-1) * m).sum(1) / m.sum(1)
    return policy, pred.mean()


def fit(mode, src, data):
    torch.manual_seed(SEED)
    actor = load("edge").train()
    probe = Forecast()
    rng = np.random.default_rng(SEED)
    streams = {}
    for r in data:
        y, v = targets(r, mode)
        r["y"] = torch.tensor(y, dtype=torch.float32)
        r["future"] = torch.tensor(v, dtype=torch.float32)
    for kind in ("draft", "combat"):
        streams[kind] = [
            cycle(
                [r for r in data if r["hero"] == h and r["kind"] == kind],
                PER_HERO * STEPS,
                rng,
            )
            for h in HEROES
        ]
    opt = torch.optim.AdamW(
        [
            {"params": actor.parameters(), "lr": 0.00032},
            {"params": probe.parameters(), "lr": 0.0016},
        ],
        weight_decay=0.005,
    )
    history = []
    losses = []
    for j in range(STEPS):
        opt.zero_grad(set_to_none=True)
        line = []
        for groups in streams.values():
            items = [r for g in groups for r in g[j * PER_HERO : (j + 1) * PER_HERO]]
            ce, bce = step(actor, probe, items, mode)
            (0.5 * (ce + 0.4 * bce)).backward()
            line.extend([ce.item(), bce.item()])
        for part in (actor, probe):
            nn.utils.clip_grad_norm_(part.parameters(), 0.65, error_if_nonfinite=True)
        opt.step()
        losses.append(line)
        if (j + 1) % 80 == 0:
            history.append(np.mean(losses, axis=0).tolist())
            print(mode, j + 1, history[-1], flush=True)
            losses.clear()
    if src != manifest() or actor.edges.count_nonzero():
        raise ValueError("training changed")
    dst = BASE / mode
    hashes = checkpoint(actor, dst)
    torch.save(probe.state_dict(), dst / "forecast.pt")
    result = {
        "mode": mode,
        "steps": STEPS,
        "source": src,
        "parameters": sum(p.numel() for p in actor.parameters()),
        "probe_parameters": sum(p.numel() for p in probe.parameters()),
        "weights": hashes,
        "tensor": digest(dst / "scratch.pt"),
        "aux": digest(dst / "forecast.pt"),
        "loss": history,
        "link": actor.link.detach().norm().item(),
    }
    (dst / "training.json").write_text(encode(result))


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    src = manifest()
    data = [r for r in rows("train") if usable(r)]
    for k in MODES:
        fit(k, src, data)


if __name__ == "__main__":
    main()
