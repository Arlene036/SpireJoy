"""Measure transfer of search distributions to independent combat play during joint PPO."""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch

import g102_train as trainer
from g26_model import batch
from g92_policy import SIZE, Practice, losses
from g102_schedule import schedule
from g106_bank import ARCHIVE, BASE, HEROES, TEST, manifest, target
from v8_collect import digest
from v9_data import decode

REPLAY = 96
NEW = ("local", "full")
original_sources = trainer.sources
original_route = trainer.route


def extract(meta):
    """Restore teacher scores before sampling temperature. Do not use its chosen index."""
    labels = {u[0]: u[1:] for u in meta["tags"]}
    for r in decode(target(meta["stream"])):
        if not r["is_combat"] or r["n_classes"] < 2:
            continue
        act, room, win, idx = labels.pop(r["index"])
        if not np.isfinite(r["logits"]).all() or r["index"] < meta["cut"]:
            raise ValueError("bad teacher state")
        r["logits"] = r["logits"] * np.float32(0.30)
        r["a"] = 0
        yield r, act, room, win, idx
    if labels:
        raise ValueError("missing combat scores")


def archive():
    groups = defaultdict(list)
    for meta in manifest(False):
        for r, act, _, win, _ in extract(meta):
            groups[meta["hero"], act > 1].append((r, win))
    if set(groups) != {(h, a) for h in HEROES for a in (True, False)} or any(
        len(x) < 16 for x in groups.values()
    ):
        raise ValueError("missing archive group")
    return list(groups.values())


def live(data):
    group = []
    for m, seq in data:
        if m["raw"]:
            continue
        for r in seq:
            if not r["is_combat"]:
                continue
            if "edge" not in r or "solved89" not in r:
                raise ValueError("no search target")
            group.append(
                (
                    {
                        k: v
                        for k, v in r.items()
                        if k not in ("edge", "branches", "solved89")
                    },
                    int(r["solved89"]),
                )
            )
    return [group]


def draw(groups, rng):
    if not groups or SIZE % len(groups):
        raise ValueError("unbalanced pool")
    return [r for g in groups for r in rng.sample(g, SIZE // len(groups))]


class Replay(Practice):
    def learn(self, data, i):
        report = super().learn(data, i)
        groups = self.pool if self.pool else live(data)
        rng = Random(10692000 + i)
        loss, stats, seen = [], Counter(), set()
        for _ in range(REPLAY):
            samples = draw(groups, rng)
            stats.update(int(y) for _, y in samples)
            seen.update(id(r) for r, _ in samples)
            b, e, z, m = batch([r for r, _ in samples])
            if e.any() or not b.is_combat.all():
                raise ValueError("unexpected search input")
            self.opt.zero_grad(set_to_none=True)
            base, card, _ = losses(self.net(b, e), z, m, b.cls_kind)
            total = base + card
            total.backward(inputs=self.params)
            torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
            self.opt.step()
            loss.append(float(total.detach()))
        self.net.zero_grad(set_to_none=True)
        return dict(
            report,
            practice106={
                "updates": len(loss),
                "loss": mean(loss),
                "defeat": stats[0],
                "clear": stats[1],
                "unique": len(seen),
                "pool_sizes": [len(g) for g in groups],
            },
        )


def sources(k):
    if k not in NEW:
        raise ValueError(k)
    deps = [
        "g106_train.py",
        "g106_bank.py",
        "GRAPH106_PLAN.md",
        "g91_policy.py",
        "g89_collect.py",
        "g26_model.py",
        "g89_policy.py",
        "v9_data.py",
    ]
    if k == "full":
        deps.append(ARCHIVE)
    return original_sources("full") | {str(p): digest(Path(p)) for p in deps}


def fit(k, n):
    if k not in NEW:
        raise ValueError(k)
    pool = archive() if k == "full" else None
    with (
        patch.object(Replay, "pool", pool, create=True),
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
