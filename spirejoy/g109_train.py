"""Matched self-distillation with a two-stream action advantage and an untouched third stream."""

import sys
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch

import g102_train as trainer
from g26_model import batch
from g92_policy import Practice, losses
from g102_schedule import schedule
from g106_train import REPLAY, archive, draw, original_route
from g106_train import sources as fixed
from g109_bank import BASE, GROUPS, INDEX, TEST, read
from v8_collect import digest

NEW = ("local", "full")
EACH = 4


def advantage(y):
    if (
        y.ndim != 3
        or y.shape[0] != 2
        or y.shape[2] != 7
        or y.shape[1] < 2
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (y > 1).any()
        or (np.diff(y[:, :, 2:5], axis=2) > 0).any()
    ):
        raise ValueError("invalid action panel")
    if not (y[:, :, 6] == 1).all():
        return None
    u = y[:, :, 2:5].mean(2) * (0.5 + 0.5 * y[:, :, 5])
    a, b = u - u.mean(1, keepdims=True)
    stable = np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)
    return np.clip(6 * stable, -3, 3)


def targets(r, k):
    if k not in NEW:
        raise ValueError(k)
    # Collector stores logits after the temperature division.
    base = r["logits"].astype(np.float64) * 0.30 / 2
    delta = advantage(r["returns"][:2])
    if delta is None:
        return None
    if delta.shape != base.shape or not np.isfinite(base).all():
        raise ValueError("menu changed")
    return (base + delta if k == "full" else base).astype(np.float32)


def forks(k):
    buckets = {key: [] for key in GROUPS}
    for r in read():
        teacher = targets(r, k)
        if teacher is not None:
            key = r["hero"], r["act"]
            row = {
                x: v
                for x, v in r.items()
                if x not in ("returns", "hero", "opening", "room", "act")
            }
            buckets[key].append(dict(row, logits=teacher, a=0))
    if min(map(len, buckets.values())) < EACH:
        raise ValueError("incomplete strata")
    return list(buckets.values())


def cross_entropy(z, t, m):
    if z.shape != m.shape or z.shape != t.shape or (m.sum(1) < 2).any():
        raise ValueError("changed support")
    target = t.detach().masked_fill(~m, -1e7).softmax(1)
    logp = z.masked_fill(~m, -1e7).log_softmax(1)
    return -(target * logp).sum(1).mean()


class Replay(Practice):
    def learn(self, data, i):
        report = super().learn(data, i)
        rng = Random(10692000 + i)
        picker = Random(10992000 + i)
        loss, stats, seen = [], Counter(), set()
        extra = []
        for step in range(REPLAY):
            samples = draw(self.pool, rng)
            stats.update(int(y) for _, y in samples)
            seen.update(id(r) for r, _ in samples)
            b, e, z, m = batch([r for r, _ in samples])
            if e.any() or not b.is_combat.all():
                raise ValueError("non-combat archive")
            self.opt.zero_grad(set_to_none=True)
            base, card, _ = losses(self.net(b, e), z, m, b.cls_kind)
            total = base + card
            loss.append(total.item())
            if step % 4 == 3:
                rows = [r for g in self.fixed for r in picker.sample(g, EACH)]
                fb, fe, fz, fm = batch(rows)
                if fe.any() or not fb.is_combat.all():
                    raise ValueError("non-combat branch")
                ce = cross_entropy(self.net(fb, fe), fz, fm)
                total = total + ce
                extra.append(ce.item())
            total.backward(inputs=self.params)
            torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
            self.opt.step()
        self.net.zero_grad(set_to_none=True)
        report["practice106"] = {
            "updates": len(loss),
            "loss": mean(loss),
            "defeat": stats[0],
            "clear": stats[1],
            "unique": len(seen),
            "pool_sizes": list(map(len, self.pool)),
        }
        report["branch109"] = {
            "steps": len(extra),
            "exposures": len(extra) * len(self.fixed) * EACH,
            "ce": mean(extra),
            "sizes": list(map(len, self.fixed)),
        }
        return report


def sources(k):
    if k not in NEW:
        raise ValueError(k)
    return fixed("full") | {
        str(p): digest(Path(p))
        for p in [
            INDEX,
            "GRAPH109_PLAN.md",
            "g109_bank.py",
            "g109_train.py",
            "g100_bank.py",
        ]
    }


def fit(k, n):
    with (
        patch.multiple(Replay, pool=archive(), fixed=forks(k), create=True),
        patch.multiple(
            trainer,
            BASE=BASE,
            TEST=TEST,
            NEW=NEW,
            route=lambda e, _: original_route(e, "full"),
            schedule=lambda _: schedule("full"),
            Practice=Replay,
            sources=sources,
        ),
    ):
        trainer.run(k, n)


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]))
