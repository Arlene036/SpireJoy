"""Balanced regression on full legal menus alongside fresh joint PPO."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from g26_model import batch
from g61_bank import BASE, rows
from v8_collect import digest


def target(raw, q, combat, enabled):
    shrink, scale, limit = (0.8, 12.0, 1.5) if combat else (0.35, 20.0, 2.0)
    v = shrink * raw + float(enabled) * (scale * q).clip(-limit, limit)
    return v - v.mean()


def criterion(z, m, y):
    n = m.sum(1)
    u = z - (z * m).sum(1, keepdim=True) / n[:, None]
    return ((F.smooth_l1_loss(u, y, reduction="none") * m).sum(1) / n).mean()


class Auxiliary:
    def __init__(self, actor, arm):
        meta = json.loads((BASE / "critic.json").read_text())
        if (
            meta["fit"] != digest(BASE / "fit/complete.json")
            or meta["targets"] != digest(BASE / "targets.npz")
            or meta["code"] != digest(Path("g61_value.py"))
        ):
            raise ValueError("unverified values")
        self.rng = np.random.default_rng(610032)
        self.groups = []
        self.model = actor
        self.optim = torch.optim.Adam(
            [p for p in actor.parameters() if p.requires_grad], lr=0.0008, eps=1e-6
        )
        data = list(rows("fit"))
        with np.load(BASE / "targets.npz") as pred:
            for name in ("draft", "combat"):
                start = 0
                group = []
                for r in data:
                    if r["kind"] != name:
                        continue
                    n = r["n_classes"]
                    q = pred[name][start : start + n]
                    start += n
                    bonus = (
                        r["bonus"]
                        if r["is_combat"]
                        else r["edge"] @ actor.edges.detach().numpy()
                    )
                    v = target(r["logits"] - bonus, q, r["is_combat"], arm == "value")
                    group.append((r, v))
                if start != len(pred[name]):
                    raise ValueError("misaligned targets")
                self.groups.append(group)

    def step(self):
        self.optim.zero_grad(set_to_none=True)
        losses = []
        for group in self.groups:
            chosen = self.rng.choice(len(group), 32, replace=False)
            data, values = zip(*(group[i] for i in chosen), strict=True)
            b, e, _, mask = batch(data)
            z = self.model.logits(b, torch.zeros_like(e))
            y = torch.zeros_like(z)
            for line, v in zip(y, values, strict=True):
                line[: len(v)] = torch.as_tensor(v)
            loss = criterion(z, mask, y)
            losses.append(float(loss.detach()))
            (0.5 * loss).backward()
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 0.5, error_if_nonfinite=True
        )
        self.optim.step()
        return losses
