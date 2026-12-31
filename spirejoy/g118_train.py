"""Distill all-action returns into the Build block, with a matched joint branch."""

import json
import sys
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean
from unittest.mock import patch

import numpy as np
import torch

import g117_train as online
from g26_eval import HEROES, encode, identity
from g26_model import batch
from g26_train import checkpoint
from g69_policy import policy
from g76_train import read_net
from g117_encounters import BASE as PREVIOUS
from g117_train import PARENT
from g118_bank import BASE, FIELDS, TEST, jobs, rows
from v8_collect import digest

EXPERIMENTS = ("terminal", "upstream", "joint")
STEPS = 6
REPEAT = 24
PRIVATE = ("base.head_ooc.", "build.", "norm.")
PANEL = BASE / "train" / "complete.json"


def source():
    return {
        str(f): digest(Path(f))
        for f in (
            "GRAPH118_PLAN.md",
            "g118_train.py",
            "g118_bank.py",
            "g69_policy.py",
            "g74_model.py",
            "g117_train.py",
            "g117_objective.py",
            "results/graph116-training.json",
            "results/graph117-training.json",
            PANEL,
            PARENT / "scratch.pt",
        )
    }


def reward(row, arm):
    if arm not in EXPERIMENTS:
        raise ValueError("unknown training arm")
    a = row["results"].mean(0)
    r = a[:, FIELDS.index("return")]
    return r if arm == "terminal" else (r + a[:, FIELDS.index("local")]) / 2


def teacher(p, value, tau):
    """Only tilt towards gains over the menu mean. Ties recover the prior."""
    if (
        value.shape != p.shape
        or not np.isfinite(value).all()
        or not tau > 0
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.isclose(p.sum(), 1)
    ):
        raise ValueError("unmatched actions")
    tilt = np.clip((value - value.mean()) / tau, -2, 2)
    q = p * np.exp(tilt)
    return 0.8 * q / q.sum() + 0.2 * p


def distribution(net, items):
    b, e, old, mask = batch(items)
    if not b.dtype.eq(10).all() or b.is_combat.any():
        raise ValueError("expected only draft menus")
    logits = policy(net, b, e, "split")[0]
    return logits.masked_fill(~mask, -1e7).log_softmax(1), mask, old, logits


@torch.no_grad()
def parity(net, items):
    error = []
    for i in range(0, len(items), 32):
        group = items[i : i + 32]
        z, m, old, logits = distribution(net, group)
        p = torch.tensor(np.concatenate([r["ps"][1] for r in group]))
        error.extend(
            [float((z[m].exp() - p).abs().max()), float((logits - old)[m].abs().max())]
        )
    if not max(error) < 5e-4:
        raise ValueError(("policy mismatch", max(error)))
    return max(error)


def batches(items):
    pools = [
        [r for r in items if r["hero"] == h and r["act118"] == a]
        for h in HEROES
        for a in (1, 2)
    ]
    if min(map(len, pools)) < 8:
        raise ValueError("insufficient menu coverage")
    for b in range(REPEAT):
        rng = Random(11813100 + b)
        yield [[r for cell in pools for r in rng.sample(cell, 8)] for _ in range(STEPS)]


class Trainer:
    def __init__(self, arm):
        self.arm = arm
        self.items = list(rows("train"))
        self.tau = float(
            np.sqrt(fmean(float(reward(r, arm).var()) for r in self.items))
        )
        for r in self.items:
            r["target"] = teacher(r["ps"][1], reward(r, arm), self.tau)
        self.groups = list(batches(self.items))
        self.params = None

    def run(self, net, index):
        if self.params is None:
            self.params = [
                p for k, p in net.named_parameters() if k.startswith(PRIVATE)
            ]
            self.opt = torch.optim.Adam(self.params, lr=0.0005, eps=1e-6)
        errors = []
        for group in self.groups[index]:
            net.zero_grad(set_to_none=True)
            logp, mask, _, _ = distribution(net, group)
            q = torch.tensor(
                np.concatenate([r["target"] for r in group]), dtype=torch.float32
            )
            loss = (q * (q.clamp_min(1e-35).log() - logp[mask])).sum() / len(group)
            loss.backward(inputs=self.params)
            torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
            self.opt.step()
            errors.append(float(loss.detach()))
        net.zero_grad(set_to_none=True)
        return {
            "steps": len(errors),
            "kl": fmean(errors),
            "index": index,
            "openings": [[r["opening"] for r in group] for group in self.groups[index]],
        }


def joint(trainer, n):
    # Use the exact same optimizer reset, rollout schedule and combat supervision
    # as the existing search imitation control. Add the draft update last.
    transfer = online.transfer
    original = online.origins
    signature = online.training_digest

    def old(fn):
        with patch.object(online, "BASE", PREVIOUS):
            return fn()

    def additional(self, data, i):
        t = transfer(self, data, i)
        t["draft118"] = trainer.run(self.net, i - 104)
        return t

    with patch.multiple(
        online,
        BASE=BASE,
        TEST=TEST,
        SCALE={"joint": 0.0},
        origins=lambda: old(original) | source(),
        training_digest=lambda: old(signature),
        transfer=additional,
    ):
        online.train("joint", n)


def train(k, n):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lock = source()
    if {t[1] for t in jobs("train")} & ({t[1] for t in jobs("hold")} | set(TEST)):
        raise ValueError("training overlap")
    origin = json.loads(Path("results/graph116-training.json").read_text())["training"][
        "control"
    ]
    if (
        digest(PARENT / "scratch.pt") != origin["tensor"]
        or identity(PARENT) != origin["weights"]
    ):
        raise ValueError("unexpected starting policy")
    trainer = Trainer(k)
    net = read_net(PARENT)
    err = parity(net, trainer.items)
    root = BASE / k
    if k == "joint":
        joint(trainer, n)
    else:
        root.mkdir()
        with (root / "train.jsonl").open("x") as log:
            for i in range(REPEAT):
                print(encode(trainer.run(net, i)), file=log, flush=True)
        checkpoint(net, root / "step200")
    final = root / "step200"
    state = read_net(final).state_dict()
    init = read_net(PARENT).state_dict()
    changed = sorted(
        key for key, tensor in state.items() if not torch.equal(tensor, init[key])
    )
    if not changed or (
        k != "joint" and not all(key.startswith(PRIVATE) for key in changed)
    ):
        raise ValueError("unexpected training scope")
    if lock != source():
        raise ValueError("changed inputs")
    record = {
        "name": k,
        "source": lock,
        "error": err,
        "tau": trainer.tau,
        "weights": identity(final),
        "tensor": digest(final / "scratch.pt"),
        "changed": changed,
        "logs": digest(root / "train.jsonl"),
        "menus": Counter(f"{r['hero']}/{r['act118']}" for r in trainer.items),
    }
    (root / "draft.json").write_text(encode(record))
    print(k, err, trainer.tau, len(changed), flush=True)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))
