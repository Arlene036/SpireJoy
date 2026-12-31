"""Add a matched combat outcome task to Focus without changing its replay sampler."""

import sys
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import torch

import g89_collect
import g106_train as offline
import g110_train as base
import g112_train as focus
from g26_eval import HEROES
from g26_model import batch
from g111_rescue import mixed
from g111_train import schedule
from g113_bank import BASE, TEST, data, pairs, path
from v8_collect import digest

WEIGHT = 0.08
INTERVAL = 4
PER_HERO = 4


def sources(k):
    old = focus.sources(k)
    if k == "local":
        return old
    if k != "full":
        raise ValueError(k)
    return old | {
        str(p): digest(Path(p))
        for p in ["GRAPH113_PLAN.md", "g113_train.py", "g113_bank.py", path("train")]
    }


def groups():
    out = {h: [] for h in HEROES}
    for h, s, r, y in data("train"):
        i, j = pairs(y)
        if len(i):
            out[h].append((r, torch.as_tensor(i), torch.as_tensor(j)))
    if any(len(v) < PER_HERO for v in out.values()):
        raise ValueError("insufficient informative hands")
    return out


def ranking(raw, samples):
    if len(samples) != len(raw):
        raise ValueError("unaligned hands")
    return torch.stack(
        [
            torch.nn.functional.softplus(z[j] - z[i]).mean()
            for z, (_, i, j) in zip(raw, samples, strict=True)
        ]
    ).mean()


class Tutor(focus.Tutor):
    def learn(self, data, i):
        if not hasattr(self, "forks"):
            self.forks = groups()
        rng = Random(11309000 + i)
        values = []
        seen = set()
        calls = 0
        original = offline.losses

        def augment(*args):
            nonlocal calls
            calls += 1
            core, card, n = original(*args)
            if calls % INTERVAL == 0:
                samples = [
                    x for h in HEROES for x in rng.sample(self.forks[h], PER_HERO)
                ]
                seen.update(id(r) for r, _, _ in samples)
                b, e, _, _ = batch([r for r, _, _ in samples])
                if e.any() or not b.is_combat.all():
                    raise ValueError("wrong training task")
                extra = ranking(self.net(b, e), samples)
                values.append(float(extra.detach()))
                core = core + WEIGHT * extra
            return core, card, n

        with patch.object(offline, "losses", augment):
            stats = super().learn(data, i)
        if calls != offline.REPLAY or len(values) != calls // INTERVAL:
            raise ValueError("auxiliary budget")
        return dict(
            stats,
            correction={
                "loss": mean(values),
                "updates": len(values),
                "rows": len(values) * len(HEROES) * PER_HERO,
                "distinct": len(seen),
                "pools": {h: len(v) for h, v in self.forks.items()},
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
