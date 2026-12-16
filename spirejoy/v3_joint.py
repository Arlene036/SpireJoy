"""A common learned build state feeds both construction and combat residuals."""

from functools import lru_cache

import numpy as np
import torch
from torch import nn

from v2_engine_probe import components
from v2_net import entities
from v2_signal import V, clean

IDS = {clean(key): i for i, (kind, key) in V.items() if kind == "card"}
E = entities().shape[-1] + 3
CTX = 2 * E + 6


@lru_cache(maxsize=8192)
def vector(idx, up=False):
    if not idx:
        return np.zeros(E, np.float32)
    return np.concatenate(
        [entities()[idx, int(up)], np.asarray(components(idx), np.float32)]
    )


def plan(role, p):
    deck = [vector(IDS.get(clean(k), 0), bool(u)) for k, u in p["deck"]]
    relics = [vector(t[2]) for t in p["tokens"] if t[1] == 8 and t[2]]

    def pool(v):
        return np.sum(v, axis=0) / np.sqrt(len(v)) if v else vector(0)

    return np.concatenate(
        [
            pool(deck),
            pool(relics),
            [
                role == "Silent",
                len(deck) / 40,
                p["act"] / 3,
                p["floor"] / 50,
                p["hp"] / 100,
                p["gold"] / 300,
            ],
        ]
    ).astype("f")


def action(idx, up, mode, extra):
    return np.concatenate([vector(idx, up), np.eye(6, dtype="f")[mode], extra]).astype(
        "f"
    )


def build(role, p):
    tok = {t[0]: t for t in p["tokens"]}

    def one(i, k):
        t = tok[p["indices"][i]]
        mode = {17: 0, 18: 1, 24: 2, 31: 3, 37: 3, 27: 4, 36: 4}.get(k)
        if mode is None:
            return action(0, False, 1, [0] * 6)
        return action(t[2] if k != 18 else 0, t[3] == 1, mode, [0] * 6)

    return plan(role, p), np.stack([one(i, k) for i, k in enumerate(p["kinds"])])


def combat(item, k, gap):
    # Only visible information, including the relative score of a legal proposal.
    hand = [vector(IDS.get(clean(a), 0)) for a in item["hand"]]
    extras = np.sum(hand, axis=0)[-3:] if hand else [0, 0, 0]
    return action(
        IDS[clean(k)],
        False,
        5,
        [
            item["turn"] / 5,
            item["energy"] / 4,
            item["hp"] / 80,
            item["room"] == "boss",
            np.arcsinh(gap / 5),
            sum(extras) / 6,
        ],
    )


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.plan = nn.Sequential(nn.Linear(CTX, 32), nn.Tanh())
        self.card = nn.Sequential(nn.Linear(E + 12, 32), nn.Tanh())
        self.head = nn.Sequential(nn.Linear(96, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, state, a):
        ctx = self.plan(state)
        enc = self.card(a)
        return self.head(torch.cat([ctx, enc, ctx * enc], -1))
