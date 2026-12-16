"""A fresh candidate-attention policy with explicit supply and interaction channels."""

import json
from functools import cache

import numpy as np
import torch
from torch import nn

from effect_rules import DATA
from v2_net import Adapter, encode
from v2_signal import V, clean
from v4_signal import TARGETS

# Partial static semantics from local IL. All entries describe mechanics only.
# See MODEL_V4.md for sources and limitations. Names never occur in the objective.
KEYWORD = {
    "ABRASIVE",
    "UNTOUCHABLE",
    "MEMENTOMORI",
    "TACTICIAN",
    "SNEAKY",
    "RICOCHET",
    "FLICKFLACK",
    "REFLEX",
}
GRANTS = {"HANDTRICK", "MASTERPLANNER"}
DISCARD_HOOK = {"TOUGHBANDAGES", "TINGSHA"}
EXHAUST_HOOK = {
    "CHARONSASHES",
    "BURNINGSTICKS",
    "DARKEMBRACE",
    "MIDNIGHT",
    "DRUMOFBATTLE",
    "FEELNOPAIN",
    "JOSSPAPER",
    "FORGOTTENSOUL",
}
CHANNELS = (
    "draw",
    "discard",
    "sly",
    "grant",
    "energy",
    "exhaust",
    "on_discard",
    "on_exhaust",
)
WIDTH = len(CHANNELS)
EXTRA = 3 * WIDTH + WIDTH**2


@cache
def tags():
    raw = json.loads((DATA / "calls.json").read_text())
    if raw["build"] != "v0.115.0":
        raise ValueError("Recheck semantic flags against local game release")
    table = np.zeros((4096, WIDTH), np.float32)
    cards = {}
    for i, (kind, k) in V.items():
        if kind not in ("card", "relic"):
            continue
        calls = set(raw["calls"].get(str(i), []))
        name = clean(k)
        if kind == "card":
            cards[name] = i
        table[i] = (
            bool(calls & {"draw", "discard_redraw"}),
            bool(calls & {"discard", "discard_redraw", "discard_choice"}),
            kind == "card" and name in KEYWORD,
            kind == "card" and name in GRANTS,
            "energy" in calls,
            "exhaust" in calls,
            kind == "relic" and name in DISCARD_HOOK,
            name in EXHAUST_HOOK,
        )
    return table, cards


def interactions(p):
    table, cards = tags()
    deck = [cards.get(clean(k), 0) for k, _ in p["deck"]]
    relics = [t[2] for t in p["tokens"] if t[1] == 8]
    # Count each permanent copy once. Ignore other candidates in supply.
    d = table[deck].sum(0) / max(1, len(deck)) ** 0.5
    r = np.log1p(table[relics].sum(0))
    t = table[[row[2] for row in p["tokens"]]]
    pairs = (t[:, :, None] * (d + r)).reshape(len(t), -1)
    return np.concatenate(
        (t, np.tile(d, (len(t), 1)), np.tile(r, (len(t), 1)), pairs), axis=1
    )


def features(c, p, h, past, *, table=None):
    x, *rest = encode(c, p, h, past, table=table)
    return (torch.cat([x, torch.from_numpy(interactions(p))], 1), *rest)


class BuildPolicy(Adapter):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(self.inp.in_features + EXTRA, 48)
        self.engine = nn.Linear(48, len(TARGETS))

    def forward(self, item):
        mix = self.representation(item)
        _, _, kind, idx, logits = item
        ref = (logits - logits.max()).div(2.5).asinh() * 1.45
        if (kind[idx] == 17).any():
            ref = 0.55 * ref
        delta = 3.5 * self.policy(mix).flatten().tanh()
        # Both prediction heads shape the shared representation during training
        # only. A card need not be played manually to be useful.
        return (
            ref + delta,
            self.v(mix.mean(0)).sigmoid(),
            self.aux(mix).sigmoid(),
            ref,
            self.engine(mix),
        )
