"""Distill the cooled teacher only after PPO. Fit matched reward menus in the PPO update."""

import sys
from collections import Counter
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import torch

import g89_policy
import g92_policy
import g97_joint as parent
from g26_model import batch
from g84_policy import TEMP, WEIGHT
from g89_policy import Ordering
from g92_policy import Practice, losses
from g98_play import BIN, configure, navdir
from g98_train import verify_counts
from g99_bank import INDEX, load
from g99_play import BASE, NEW, TEST, route
from v8_collect import digest

TEACHER = 0.30
PER_ACT = 24
original_sources = parent.sources


def nav(_):
    return navdir("fixed")


def sources(k):
    with patch.object(parent, "navdir", nav):
        files = original_sources(k)
    names = [
        "GRAPH99_PLAN.md",
        "g99_train.py",
        "g99_bank.py",
        "g99_play.py",
        "g98_train.py",
        "g98_play.py",
        "g98_runner.py",
        "g84_policy.py",
        "g89_policy.py",
        "g92_policy.py",
        BIN,
        nav(k) / "training.json",
    ]
    if k != "teach":
        names.append(INDEX)
    return files | {str(p): digest(Path(p)) for p in names}


def cooled(raw, teacher, mask, kind):
    # Only the target distribution changes. Sampling, stored logits and PPO stay at T=1.
    return losses(raw, teacher / TEACHER, mask, kind)


def target(y, flat=False):
    if y.ndim != 3 or y.shape[0] != 3 or y.shape[1] < 2 or y.shape[2] != 3:
        raise ValueError("expected three streams per legal action")
    if not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
        raise ValueError("invalid returns")
    if not (y[:, :, 2] == 1).all():
        return None
    u = y[:, :, :2].mean((0, 2))
    if np.ptp(u) < 1e-8:
        return None
    v = torch.as_tensor(u - u.max(), dtype=torch.float32)
    return torch.softmax(torch.zeros_like(v) if flat else v / TEMP, 0)


def rows(k):
    pool = {1: [], 2: []}
    if k == "teach":
        return pool
    for r in load("train"):
        if r["opening"] in TEST or r["dtype"] != 10:
            raise ValueError("invalid menu")
        q = target(r.pop("returns"), k == "flat")
        if q is not None:
            if len(q) != r["n_classes"]:
                raise ValueError("incomplete menu")
            verify_counts(r, True)
            r.update(a=0, logits=np.zeros(len(q), np.float32))
            pool[r["act"]].append((r, q))
    return pool


def all_actions(net, items):
    records, labels = zip(*items, strict=True)
    b, edge, _, m = batch(records)
    if b.is_combat.any() or not b.dtype.eq(10).all() or edge.any():
        raise ValueError("expected raw reward menu")
    z = net(b, edge).masked_fill(~m, -1e7)
    q = torch.cat(labels)
    return -(q * z.log_softmax(1)[m]).sum() / len(labels)


def run(k, n):
    if k not in NEW:
        raise ValueError(k)
    pool = rows(k)

    class Tutor(Practice):
        def learn(self, data, i):
            t = super().learn(data, i)
            counts = Counter()
            for _, seq in data:
                for r in seq:
                    counts.update(verify_counts(r, True))
            return dict(t, copies=counts, target_temperature=TEACHER)

    def joint(*args):
        rng = Random(990202 + args[5])
        chosen = (
            []
            if k == "teach"
            else [v for part in pool.values() for v in rng.sample(part, PER_ACT)]
        )
        losses = []

        class MenuGradients(Ordering):
            def zero_grad(self, set_to_none):
                super().zero_grad(set_to_none)
                if chosen:
                    l = all_actions(self.net, chosen)
                    (WEIGHT * l).backward()
                    losses.append(float(l.detach()))

        with patch.object(g89_policy, "Ordering", MenuGradients):
            info = g89_policy.joint(*args)
        steps = info["steps"]
        if chosen and (len(losses) < steps or not np.isfinite(losses).all()):
            raise ValueError("missing gradients")
        info["menus99"] = {
            "available": [len(v) for v in pool.values()],
            "count": len(chosen),
            "loss": losses[:steps],
        }
        return info

    with (
        patch.multiple(
            parent,
            BASE=BASE,
            TEST=TEST,
            NEW=NEW,
            route=route,
            configure=configure,
            Practice=Tutor,
            sources=sources,
            navdir=nav,
            joint=joint,
        ),
        patch.object(g92_policy, "losses", cooled),
    ):
        parent.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
