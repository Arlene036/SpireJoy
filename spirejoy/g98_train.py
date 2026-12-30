"""Reuse the locked joint continuation, adding controlled battle practice and copy checks."""

import sys
from collections import Counter
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import torch

import g97_joint as parent
from g26_model import batch
from g86_policy import pair_loss
from g92_policy import Practice
from g98_bank import INDEX, load
from g98_play import BASE, BIN, NEW, PRACTICE, TEST, configure, corrected, navdir, route
from v8_collect import digest

EXTRA = 8
SIZE = 48


def sources(k):
    with patch.object(parent, "navdir", navdir):
        files = parent_sources(k)
    names = [
        "GRAPH98_PLAN.md",
        "g98_train.py",
        "g98_bank.py",
        "g98_play.py",
        "g98_runner.py",
        "g98_eval.py",
        BIN,
        navdir(k) / "training.json",
        navdir(k) / "build.e2ew",
    ]
    if k in PRACTICE:
        names.append(INDEX)
    return files | {str(p): digest(Path(p)) for p in names}


parent_sources = parent.sources


def verify_counts(r, enabled):
    counts = Counter()
    if r["dtype"] != 10 or r["is_combat"]:
        return counts
    ids = {
        v: w
        for i, v, w in zip(r["pool_tok"], r["pool_vid"], r["pool_w"], strict=True)
        if r["sec"][i] == 27
    }
    for j, kind in zip(r["cls_tok"], r["cls_kind"], strict=True):
        if kind != 17 or r["sec"][j] != 32:
            continue
        v = int(r["cat"][j, 17])
        if v <= 11:
            continue
        w = ids.get(v, 0)
        x = float(r["cont"][j, 169])
        if enabled and x != float(np.float16(float(w) / 5)):
            raise ValueError(("bad count", v, x, w))
        counts.update(
            offers=1,
            duplicate=int(w > 0),
            filled=int(x > 0),
            mismatch=int(x != float(np.float16(float(w) / 5))),
        )
    return counts


def weights(results):
    if (
        results.ndim != 3
        or results.shape[0] != 3
        or results.shape[2] != 3
        or not np.isfinite(results).all()
    ):
        raise ValueError("invalid streams")
    valid = results[:, :, 2].all(1)
    if not valid.any():
        return None
    # Terminal W and J retain their original meaning in PPO. Only auxiliary
    # practice compares current fight outcomes, independent of later battles.
    score = results[valid, :, :2].mean((0, 2))
    delta = score[:, None] - score[None, :]
    return torch.tensor(
        np.maximum(delta, 0) / (len(score) * (len(score) - 1) / 2), dtype=torch.float32
    )


def practice(net, teacher, rows, i):
    rng = Random(980700 + i)
    losses = []
    for _ in range(EXTRA):
        selected = rng.sample(rows, SIZE)
        b, e, _, m = batch([r for r, y in selected])
        if e.any() or not b.is_combat.all():
            raise ValueError("wrong scope")
        pairs = torch.zeros(*m.shape, m.shape[1])
        for j, (r, y) in enumerate(selected):
            n = r["n_classes"]
            if y.shape != (n, n) or int(m[j].sum()) != n:
                raise ValueError("incomplete options")
            pairs[j, :n, :n] = y
        teacher.opt.zero_grad(set_to_none=True)
        loss = pair_loss(net(b, e), pairs)
        loss.backward(inputs=teacher.params)
        torch.nn.utils.clip_grad_norm_(teacher.params, 0.5, error_if_nonfinite=True)
        teacher.opt.step()
        losses.append(float(loss.detach()))
    return losses


def run(k, n):
    if k not in NEW:
        raise ValueError(k)
    rows = []
    if k in PRACTICE:
        for r in load("train", PRACTICE[k]):
            y = weights(r.pop("returns"))
            if y is not None:
                r.update(a=0, logits=np.zeros(r["n_classes"], np.float32))
                rows.append((r, y))

    class Tutor(Practice):
        def learn(self, data, i):
            t = super().learn(data, i)
            checks = Counter()
            for _, seq in data:
                for r in seq:
                    checks.update(verify_counts(r, corrected(k)))
            t.update(copies=checks, positions=len(rows))
            if k in PRACTICE:
                t.update(extra98=practice(self.net, self, rows, i))
            return t

    with patch.multiple(
        parent,
        BASE=BASE,
        TEST=TEST,
        NEW=NEW,
        route=route,
        configure=configure,
        Practice=Tutor,
        sources=sources,
        navdir=navdir,
    ):
        parent.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
