"""A controlled change to the all-action learner: supervise pre-bias score gaps."""

import json
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

import g120_train as old
from g26_eval import encode
from g26_model import batch
from g69_policy import policy
from g120_bank import rows
from g120_train import STEPS, per_stream
from g121_play import ARMS, NEW, TEST, folder
from v8_collect import digest

OUT = Path("results/graph121-training.json")
MIX = 0.25
ORIGINAL = old.locks


def locks():
    info = json.loads(old.OUT.read_text())["actors"]["joint"]
    source = ORIGINAL()
    if (
        source != info["source"]
        or digest(folder(ARMS["kl"]) / "scratch.pt") != info["tensor"]
        or digest(folder(ARMS["kl"]).parent / "train.jsonl") != info["log"]
        or folder(ARMS["parent"]) != old.PARENT
        or set(TEST) & set().union(*(a for a, _ in old.SPLIT.values()))
    ):
        raise ValueError("unmatched experiment")
    return source | {
        str(p): digest(p)
        for p in (
            old.OUT,
            Path(__file__),
            Path("GRAPH121_PLAN.md"),
            Path("g121_play.py"),
            Path("g120_train.py"),
        )
    }


def pairs(y):
    """Rows win over columns. Require a material gap on multiple paired streams."""
    if not np.isfinite(y).all() or y.ndim != 2 or y.shape[0] < 2:
        raise ValueError("need paired streams")
    gap = y[:, :, None] - y[:, None, :]
    low = gap.mean(0) - 0.5 * gap.std(0, ddof=1) / np.sqrt(len(y))
    weight = np.maximum(0.0, low) * ((gap > 0.005).sum(0) >= 2)
    return weight / max(1e-12, weight.sum())


def rank_loss(scores, items):
    w = torch.nn.utils.rnn.pad_sequence(
        [
            F.pad(
                torch.as_tensor(r["rank"], dtype=scores.dtype),
                (0, scores.shape[1] - len(r["rank"])),
            )
            for r in items
        ],
        batch_first=True,
    )
    if w.shape[1] != scores.shape[1]:
        raise ValueError("wrong menu width")
    gaps = scores.unsqueeze(2) - scores.unsqueeze(1)
    return (w * F.softplus(-gaps)).sum() / len(items)


def update(u, net, group, step):
    b, edge, _, mask = batch(group)
    scores, raw = policy(net, b, edge, "split")
    logp = (
        (scores / (0.30 if u.kind == 1 else 1.0))
        .masked_fill(~mask, -1e7)
        .log_softmax(1)
    )
    q = torch.tensor(np.concatenate([r["target"] for r in group]), dtype=torch.float32)
    kl = (q * (q.clamp_min(1e-35).log() - logp[mask])).sum() / len(group)
    rank = rank_loss(raw, group)
    u.opt.zero_grad(set_to_none=True)
    (kl + MIX * rank).backward(inputs=u.params)
    torch.nn.utils.clip_grad_norm_(u.params, 0.5, error_if_nonfinite=True)
    u.opt.step()
    return {
        "index": step,
        "kind": u.kind,
        "kl": kl.item(),
        "rank": rank.item(),
        "openings": [r["opening"] for r in group],
    }


def sample(u, step):
    rng = Random(1200000 + u.kind * 1000 + step)
    return [r for pool in u.pools for r in rng.sample(pool, 16)]


class Ranked(old.Update):
    def __init__(self, net, kind, data):
        super().__init__(net, kind, data)
        for r in self.items:
            r["rank"] = pairs(per_stream(r["results"]))

    def step(self, net, step):
        return update(self, net, sample(self, step), step)


def bind():
    return patch.multiple(
        old, ARMS=ARMS, NEW=NEW, folder=folder, locks=locks, Update=Ranked
    )


def logs(arm):
    return list(
        map(
            json.loads,
            (folder(ARMS[arm]).parent / "train.jsonl").read_text().splitlines(),
        )
    )


def validate():
    with bind():
        doc = old.validate()
    a, b = logs("joint"), logs("kl")
    if not all(
        all(x[t] == y[t] for t in ("index", "kind", "openings"))
        and np.isfinite(x["rank"])
        for x, y in zip(a, b, strict=True)
    ):
        raise ValueError("paired budget mismatch")
    doc.update(mix=MIX, steps=STEPS, matched_batches=True)
    for kind in (1, 10):
        stats = doc["actors"]["joint"]["stats"][str(kind)]
        z = [r["rank"] for r in a if r["kind"] == kind]
        stats.update(
            rank_first=float(np.mean(z[:12])), rank_last=float(np.mean(z[-12:]))
        )
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = list(rows("train"))
    start = locks()
    with bind():
        for key in NEW:
            old.train(key, data, start)
    OUT.write_text(encode(validate()) + "\n")
