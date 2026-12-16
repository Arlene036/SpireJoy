"""Shared, action-equivariant continuation model. No vocabulary or target pick list."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from v6_model import DraftPolicy, reward_menu


def rule_rescale(item, radius):
    """Invertible radial compression. Retain the direction and order of all norms."""
    x, *rest = item
    if not radius.item():
        return item
    rules = x[:, 304:336]
    r = rules.norm(dim=-1, keepdim=True) / radius
    ratio = r.asinh() / r.clamp_min(torch.finfo(r.dtype).tiny) / math.asinh(1.0)
    return (torch.cat([x[:, :304], rules * ratio, x[:, 336:]], dim=1), *rest)


def rule_unit(item):
    """Normalize the combined 32-D rule block of each token, leaving zero rows zero."""
    x, *rest = item
    rules = F.normalize(x[:, 304:336], dim=-1)
    return (torch.cat([x[:, :304], rules, x[:, 336:]], dim=1), *rest)


def continuation_inputs(item, z, usage, events):
    """Public action features and predictions from the frozen contextual encoder."""
    x, _, _, idx, _ = item
    # 48 latent, 9 simulated probes, 5 per object, 8 global, 88 mechanic,
    # 2 use/retention and 8 event estimates. No original action logits.
    return torch.cat(
        (z, x[idx, 336:345], x[idx, 555:], usage, events.sigmoid()), dim=-1
    )


class Continuation(nn.Module):
    """Compare legal actions, including the current build. No positional encoding."""

    def __init__(self):
        super().__init__()
        self.project = nn.Linear(168, 32)
        self.layer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=4,
            dim_feedforward=96,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(32)
        self.outcomes = nn.Linear(32, 3)
        self.gain = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.gain.weight)

    def forward(self, x):
        h = self.norm(self.layer(self.project(x)))
        gain = self.gain(h).squeeze(-1)
        return self.outcomes(h).sigmoid(), gain - gain.mean(-1, keepdim=True)


class Policy(DraftPolicy):
    """One set of weights and one scoring rule for both roles."""

    def __init__(self):
        super().__init__()
        self.requires_grad_(False)
        self.planner = Continuation()
        self.register_buffer("radius", torch.tensor(0.0))
        self.register_buffer("scale", torch.tensor(0.0))
        self.register_buffer("gain_scale", torch.tensor(1.0))

    def components(self, item):
        item = self.rule_inputs(item)
        z = self.representation(item)
        usage = self.aux(z).sigmoid()
        events = self.engine(z)
        x = continuation_inputs(item, z, usage, events)
        return (
            x,
            3.5 * self.policy(z).flatten().tanh(),
            self.v(z.mean(0)).sigmoid(),
            usage,
            events,
        )

    def rule_inputs(self, item):
        return rule_rescale(item, self.radius)

    def parts(self, item):
        x, own, v, usage, events = self.components(item)
        predictions, gain = self.planner(x)
        # Softly bound both tails of the compressed reference around the menu
        # mean. This is the same transformation for each legal action.
        if self.scale.item():
            b = item[-1]
            prior = 0.55 * 1.45 * ((b - b.max()) / 2.5).asinh()
            ref = self.scale * ((prior - prior.mean()).tanh())
        else:
            ref = torch.zeros_like(own)
        raw = own + self.gain_scale * gain + ref
        return raw, v, usage, ref, events, own, gain, predictions

    def forward(self, item):
        if not reward_menu(item):
            return super().forward(item)
        return self.parts(item)[:5]


class UnitPolicy(Policy):
    """Isolated L2 ablation. Mark the state so rollout caches cannot collide."""

    def __init__(self):
        super().__init__()
        self.register_buffer("unit_rules", torch.tensor(True))

    def rule_inputs(self, item):
        return rule_unit(item)
