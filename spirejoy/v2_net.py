"""Frozen allchar transformer + structured candidate cross-attention residual."""

from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from effect_rules import DATA, compile_rules, frozen_inputs
from effect_train import EffectEncoder, samples
from v2_env import ROOT
from v2_signal import V, clean, opt


def build_features():
    build, emb, prior = frozen_inputs()
    # Offline experiment only. Also include measured effects for the simulator version.
    table, cols = compile_rules(build, cross_version_probe=True)
    chk = torch.load(DATA / "auxiliary.pt", weights_only=True)
    assert cols == chk["columns"] and chk["simulator"] == build and chk["offline_only"]
    enc = EffectEncoder(table)
    enc.load_state_dict(chk["encoder"])
    with torch.no_grad():
        aux = enc(torch.arange(4096)[:, None], torch.arange(2)[None, :]).numpy()
    ids, up, _, y, _, _ = samples()
    stats = np.zeros((4096, 2, 9), np.float32)
    for i in np.unique(ids):
        for u in (0, 1):
            obs = y[(ids == i) & (up == u)]
            if len(obs):
                stats[i, u, :8] = obs.mean(0)
                stats[i, u, 8] = len(obs) / (len(obs) + 20)
    common = np.concatenate([emb / (emb.std() + 1e-8) * 0.12, prior * 2], axis=1)
    out = np.concatenate(
        [np.repeat(common[:, None, :], 2, axis=1), aux.clip(-4, 4), stats * 2], axis=2
    )
    out[0] = 0
    ROOT.mkdir(exist_ok=True, parents=True)
    np.save(ROOT / "entities.npy", out)


@lru_cache
def entities():
    return np.load(ROOT / "entities.npy")


def encode(role, p, hist, past, *, table=None):
    assert len(hist) == p["seen"]
    records = p["tokens"]
    seq = {r[0]: j for j, r in enumerate(records)}
    idx = np.array([seq[i] for i in p["indices"]])
    ids = np.array([r[2] for r in records])
    ups = np.array([int(r[3] == 1) for r in records])
    aux = np.array([r[4] for r in records])
    if table is None:
        table = entities()
    token = table[ids, ups] + 0.25 * table[aux, 0].sum(1)
    sec = np.array([r[1] for r in records])
    kinds = np.zeros(len(sec), int)
    kinds[idx] = p["kinds"]
    nums = np.zeros((len(sec), 210), dtype=np.float32)
    for j, t in enumerate(records):
        for col, val in t[-1]:
            nums[j, col] = val
    plays = Counter(clean(r[4]) for r in hist if r[6] == "play" and r[4])
    left = Counter(clean(k) for r in hist if r[6] == "end_turn" for k in r[9])
    copies = Counter(clean(k) for k, _ in p["deck"])
    latest = {
        opt(r, r["selected"]): r["floor"]
        for r in past
        if r["kinds"][r["selected"]] in (17, 24, 25)
    }
    names = [clean(V[i][1]) for i in ids]
    detail = np.array(
        [
            [
                ups[j],
                copies[k] / 3,
                plays[k] / 10,
                left[k] / 10,
                (p["floor"] - latest[i]) / 50 if i in latest else -1,
            ]
            for j, (i, k) in enumerate(zip(ids, names, strict=True))
        ],
        np.float32,
    )
    global_ = np.array(
        [
            role == "Silent",
            p["act"] / 3,
            p["floor"] / 50,
            p["hp"] / 100,
            p["max_hp"] / 100,
            p["gold"] / 300,
            len(p["deck"]) / 40,
            len(hist) / 800,
        ],
        np.float32,
    )
    x = np.concatenate([token, nums, detail, np.tile(global_, (len(sec), 1))], axis=1)
    return tuple(
        torch.from_numpy(i)
        for i in [x, sec, kinds, idx, np.asarray(p["logits"], np.float32)]
    )


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.open_draft = False
        self.inp = nn.Linear(entities().shape[-1] + 223, 48)
        self.sec = nn.Embedding(64, 48)
        self.kind = nn.Embedding(128, 48, padding_idx=0)
        self.mix = nn.Sequential(nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 48))
        self.key = nn.Linear(48, 48)
        self.q = nn.Linear(48, 48)
        self.body = nn.Sequential(nn.Linear(144, 48), nn.SiLU(), nn.LayerNorm(48))
        self.policy = nn.Linear(48, 1, bias=False)
        nn.init.zeros_(self.policy.weight)
        self.aux = nn.Linear(48, 2)
        self.v = nn.Linear(48, 2)

    def representation(self, item):
        x, sec, kind, idx, _ = item
        h = self.mix(self.inp(x) + 0.14 * (self.sec(sec) + self.kind(kind)))
        query = h[idx]
        attn = (self.q(query) @ self.key(h).T / 6.93).softmax(-1)
        context = attn @ h
        return self.body(torch.cat((query, context, query * context), dim=1))

    def forward(self, item):
        _, _, kind, idx, logits = item
        mix = self.representation(item)
        delta = 3.5 * torch.tanh(self.policy(mix).flatten())
        # Rescale the teacher for both training and serving. Zero residual preserves ranking.
        scores = torch.asinh((logits - logits.max()) / 2.5) * 1.45
        usage = self.aux(mix).sigmoid()
        if self.open_draft and (kind[idx] == 17).any():
            # Weaken the whole reward-screen prior, and center future usability among
            # the offered cards only. No bonus to skip or to any particular card.
            scores = 0.55 * scores
            card = kind[idx] == 17
            expected = usage[:, 0] - usage[:, 1]
            delta = delta + 2.0 * card * (expected - expected[card].mean())
        return (
            scores + delta,
            self.v(mix.mean(0)).sigmoid(),
            usage,
            scores,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    build_features()
