"""Joint stage-two continuation with abstaining legal-action comparisons."""

import sys
from collections import Counter
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import torch

import g89_policy
import g97_joint as parent
from g26_model import batch
from g89_policy import Ordering
from g92_policy import Practice
from g98_play import BIN, configure, navdir
from g98_train import verify_counts
from g100_bank import INDEX, load
from g100_play import BASE, NEW, TEST, route
from v8_collect import digest

TEACHER = 1.0
PER_GROUP = 16
WEIGHT = 0.08
original_sources = parent.sources


def nav(_):
    return navdir("fixed")


def sources(k):
    with patch.object(parent, "navdir", nav):
        files = original_sources(k)
    names = [
        "GRAPH100_PLAN.md",
        "g100_train.py",
        "g100_bank.py",
        "g100_play.py",
        "g98_train.py",
        "g98_play.py",
        "g98_runner.py",
        "g84_policy.py",
        "g89_policy.py",
        "g92_policy.py",
        BIN,
        nav(k) / "training.json",
    ]
    names.append(INDEX)
    return files | {str(p): digest(Path(p)) for p in names}


def utilities(y, k):
    if y.ndim != 3 or y.shape[0] != 3 or y.shape[1] < 2 or y.shape[2] != 7:
        raise ValueError("incomplete legal menu")
    if (
        not np.isfinite(y).all()
        or (y < 0).any()
        or (y > 1).any()
        or (np.diff(y[:, :, 2:5], axis=2) > 0).any()
    ):
        raise ValueError("invalid returns")
    if not (y[:, :, 6] == 1).all():
        return None
    progress = {
        "terminal": y[:, :, 0],
        "soon": y[:, :, 2],
        "full": y[:, :, 2:5].mean(2),
    }
    return (progress[k] + y[:, :, 1]) / 2


def weights(u):
    """Rows beat columns. An undecided pair has zero weight in both directions."""
    n = u.shape[1]
    d = u[:, :, None] - u[:, None, :]
    margin = d.mean(0)
    ok = ((d > 0.005).sum(0) >= 2) & (margin > 0.005)
    w = np.where(ok, np.minimum(margin / 0.05, 1.0), 0.0)
    return torch.as_tensor(w / (n * (n - 1) / 2), dtype=torch.float32)


def rows(k):
    pool = {(a, t): [] for a in (1, 2) for t in (1, 10)}
    for r in load("train"):
        if r["opening"] in TEST or (r["depth"] == 1) != bool(r["is_combat"]):
            raise ValueError("incorrect split or family")
        u = utilities(r.pop("returns"), k)
        if u is not None:
            if u.shape[1] != r["n_classes"]:
                raise ValueError("missing action")
            verify_counts(r, True)
            r.update(a=0, logits=np.zeros(r["n_classes"], np.float32))
            pool[r["act"], r["depth"]].append((r, weights(u)))
    return pool


def rank_loss(z, labels):
    w = torch.zeros(len(labels), z.shape[1], z.shape[1], dtype=z.dtype, device=z.device)
    for i, q in enumerate(labels):
        w[i, : len(q), : len(q)] = q
    return (
        w * torch.nn.functional.softplus(z[:, None, :] - z[:, :, None])
    ).sum() / len(labels)


def all_actions(net, items):
    # Keep each forward homogeneous. Both objectives still update shared embeddings.
    parts = [[v for v in items if bool(v[0]["is_combat"]) == c] for c in (False, True)]
    return sum(len(group) * tower_loss(net, group) for group in parts if group) / len(
        items
    )


def tower_loss(net, items):
    records, labels = zip(*items, strict=True)
    b, edge, _, m = batch(records)
    if edge.any() or any(
        int(mask.sum()) != len(q) for mask, q in zip(m, labels, strict=True)
    ):
        raise ValueError("wrong action space")
    return rank_loss(net(b, edge), labels)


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
        rng = Random(1000202 + args[5])
        chosen = [v for part in pool.values() for v in rng.sample(part, PER_GROUP)]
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
        info["menus100"] = {
            "available": [len(v) for v in pool.values()],
            "count": len(chosen),
            "ordered": sum(int((q > 0).sum()) for _, q in chosen),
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
    ):
        parent.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
