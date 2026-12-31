"""Separate repeatable fight-clear evidence from conditional Joy evidence."""

import sys
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch

import g89_collect
import g106_train as offline
import g110_train as base
import g112_train as focus
from g26_eval import HEROES
from g26_model import batch
from g111_rescue import mixed
from g111_train import schedule
from g113_bank import path
from g113_train import INTERVAL, PER_HERO, WEIGHT
from g114_bank import BASE, TEST, data
from v8_collect import digest

TASKS = ("clear", "joy")


def sources(k):
    old = focus.sources(k)
    if k == "local":
        return old
    if k != "full":
        raise ValueError(k)
    return old | {
        str(p): digest(Path(p))
        for p in [
            "GRAPH114_PLAN.md",
            "g114_train.py",
            "g114_bank.py",
            "g113_train.py",
            "g113_bank.py",
            path("train"),
            BASE / "train.json",
        ]
    }


def tasks(y):
    if (
        y.ndim != 3
        or y.shape[0] != 4
        or y.shape[2] != 2
        or not np.isin(y[..., 0], (0, 1)).all()
        or not ((0 <= y) & (y <= 1)).all()
    ):
        raise ValueError("four matched survival and Joy observations required")
    w, q = y[..., 0], y[..., 1]
    diff = w[:, :, None] - w[:, None, :]
    clear = (diff >= 0).all(0) & (diff[:2] > 0).any(0) & (diff[2:] > 0).any(0)
    safe = w.all(0)
    joy = (
        safe[:, None]
        & safe[None, :]
        & ((q[:, :, None] - q[:, None, :]) > 0.02 / 0.30).all(0)
    )
    return {"clear": np.where(clear), "joy": np.where(joy)}


def groups():
    out = {h: {t: [] for t in TASKS} for h in HEROES}
    for h, _, r, y in data():
        for t, (i, j) in tasks(y).items():
            if len(i):
                out[h][t].append((r, torch.as_tensor(i), torch.as_tensor(j)))
    if PER_HERO % len(TASKS) or any(
        len(v) < PER_HERO // len(TASKS) for z in out.values() for v in z.values()
    ):
        raise ValueError("insufficient hands")
    return out


def sizes(pool):
    return {h: {t: len(v) for t, v in p.items()} for h, p in pool.items()}


def bounded(d):
    return 1 - d * torch.rsqrt(4 + d.square())


class Tutor(focus.Tutor):
    def learn(self, data, i):
        if not hasattr(self, "forks"):
            self.forks = groups()
        rng = Random(11409000 + i)
        values = {t: [] for t in TASKS}
        seen = set()
        calls = 0
        original = offline.losses

        def augment(*args):
            nonlocal calls
            calls += 1
            core, card, n = original(*args)
            if calls % INTERVAL == 0:
                samples = [
                    (t, *x)
                    for t in TASKS
                    for h in HEROES
                    for x in rng.sample(self.forks[h][t], PER_HERO // len(TASKS))
                ]
                seen.update(id(r) for _, r, _, _ in samples)
                b, e, _, _ = batch([r for _, r, _, _ in samples])
                if e.any() or not b.is_combat.all():
                    raise ValueError("wrong training task")
                losses = []
                for z, (t, _, a, j) in zip(self.net(b, e), samples, strict=True):
                    loss = bounded(z[a] - z[j]).mean()
                    losses.append(loss)
                    values[t].append(float(loss.detach()))
                core = core + WEIGHT * torch.stack(losses).mean()
            return core, card, n

        with patch.object(offline, "losses", augment):
            stats = super().learn(data, i)
        count = calls // INTERVAL * len(HEROES) * PER_HERO
        if calls != offline.REPLAY or any(
            len(v) * len(TASKS) != count for v in values.values()
        ):
            raise ValueError("auxiliary budget")
        return dict(
            stats,
            correction={
                "loss": mean(mean(v) for v in values.values()),
                "per_task": {t: mean(v) for t, v in values.items()},
                "updates": calls // INTERVAL,
                "rows": count,
                "distinct": len(seen),
                "pools": sizes(self.forks),
            },
        )


def train(n):
    if set(TEST).intersection(x[1] for group in schedule("full") for x in group):
        raise ValueError("test leak")
    with (
        patch.multiple(
            base,
            BASE=BASE,
            sources=sources,
            schedule=schedule,
            archive=focus.archive,
            Tutor=Tutor,
        ),
        patch.object(g89_collect, "evaluate", mixed),
    ):
        base.run("full", n)


if __name__ == "__main__":
    train(int(sys.argv[1]))
