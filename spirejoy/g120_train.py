"""Matched private-block updates from common all-action returns after the scratch PPO stage."""

import json
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch

from g26_eval import HEROES, encode, identity
from g26_model import batch
from g26_train import checkpoint
from g69_policy import policy
from g76_train import read_net
from g118_train import PRIVATE, teacher
from g119_entries import SPLIT
from g120_bank import BASE, FIELDS, KINDS, rows
from g120_play import ARMS, NEW, TEST, folder
from v8_collect import digest

PARENT = folder(ARMS["parent"])
SCOPES = {10: PRIVATE, 1: ("base.blocks.1.", "base.head_combat.", "base.norm.")}
STEPS = 144
LR = {10: 0.0005, 1: 0.00015}
ACTIVE = {"build_only": (10,), "combat_only": (1,), "joint": KINDS}
ANCESTOR = Path("results/graph118-training.json")
OUT = Path("results/graph120-training.json")


def locks():
    a = json.loads(ANCESTOR.read_text())["actors"]["joint"]
    if a["tensor"] != digest(PARENT / "scratch.pt") or a["weights"] != identity(PARENT):
        raise ValueError("unverified initialization")
    train, hold = (SPLIT[k][0] for k in ("train", "hold"))
    if train & hold or (train | hold) & set(TEST):
        raise ValueError("reused openings")
    return {
        str(f): digest(Path(f))
        for f in (
            ANCESTOR,
            "GRAPH120_PLAN.md",
            "g120_train.py",
            "g120_bank.py",
            "g119_entries.py",
            "g118_train.py",
            "g69_policy.py",
            "g74_model.py",
            "g76_train.py",
            "g26_train.py",
            PARENT / "scratch.pt",
            BASE / "train/complete.json",
        )
    }


def per_stream(results):
    return sum(
        weight * results[:, :, FIELDS.index(k)]
        for k, weight in (("now", 0.50), ("return", 0.25), ("local", 0.25))
    )


def value(results):
    """Shrink at the opening level. Stream-level evaluation always uses raw payouts."""
    y = per_stream(results)
    if not np.isfinite(y).all() or len(y) < 2:
        raise ValueError("need multiple paired streams")
    diff = y - y.mean(1, keepdims=True)
    mean = diff.mean(0)
    err = diff.std(0, ddof=1) / np.sqrt(len(y))
    return np.sign(mean) * np.maximum(abs(mean) - 0.5 * err, 0)


def distribution(net, items):
    b, e, z, m = batch(items)
    if not (b.dtype.eq(1).all() or b.dtype.eq(10).all()):
        raise ValueError("mixed towers")
    y = policy(net, b, e, "split")[0] / (0.30 if b.is_combat.all() else 1.0)
    return y.masked_fill(~m, -1e7).log_softmax(1), m, z, y


@torch.no_grad()
def replay(net, items, check=False):
    probs = []
    err = 0.0
    for i in range(0, len(items), 32):
        group = items[i : i + 32]
        logp, m, z, y = distribution(net, group)
        ps = [p[mask].double().exp().numpy() for p, mask in zip(logp, m, strict=True)]
        if check:
            err = max(
                err,
                float((z - y)[m].abs().max()),
                max(
                    float(abs(r["prob"] - p).max())
                    for r, p in zip(group, ps, strict=True)
                ),
            )
        probs.extend(ps)
    if not err < 5e-4:
        raise ValueError(("score disagreement", err))
    return probs, err


class Update:
    def __init__(self, net, kind, data):
        self.kind = kind
        self.items = [r for r in data if r["dtype"] == kind]
        _, self.err = replay(net, self.items, True)
        self.tau = float(
            np.sqrt(fmean(float(value(r["results"]).var()) for r in self.items))
        )
        if self.tau <= 0:
            raise ValueError("no informative signals")
        self.params = [
            p for k, p in net.named_parameters() if k.startswith(SCOPES[kind])
        ]
        self.opt = torch.optim.Adam(self.params, lr=LR[kind], eps=1e-6)
        for r in self.items:
            r["target"] = teacher(
                r["prob"].astype(float), value(r["results"]), self.tau
            )
        self.pools = [[r for r in self.items if r["hero"] == h] for h in HEROES]

    def step(self, net, step):
        rng = Random(1200000 + self.kind * 1000 + step)
        group = [r for pool in self.pools for r in rng.sample(pool, 16)]
        logp, m, _, _ = distribution(net, group)
        q = torch.tensor(
            np.concatenate([r["target"] for r in group]), dtype=torch.float32
        )
        loss = (q * (q.clamp_min(1e-35).log() - logp[m])).sum() / len(group)
        self.opt.zero_grad(set_to_none=True)
        loss.backward(inputs=self.params)
        torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
        self.opt.step()
        return {
            "index": step,
            "kind": self.kind,
            "kl": float(loss.detach()),
            "openings": [r["opening"] for r in group],
        }


def train(arm, data, source):
    net = read_net(PARENT)
    updates = [Update(net, k, data) for k in ACTIVE[arm]]
    path = folder(ARMS[arm])
    path.parent.mkdir(exist_ok=True)
    logs = path.parent / "train.jsonl"
    with logs.open("x") as out:
        for step in range(STEPS):
            for update in updates:
                print(encode(update.step(net, step)), file=out)
    checkpoint(net, path)
    if source != locks():
        raise ValueError("training inputs changed")
    info = {
        "source": source,
        "log": digest(logs),
        "tensor": digest(path / "scratch.pt"),
        "weights": identity(path),
        "stats": {
            str(x.kind): {
                "menus": len(x.items),
                "tau": x.tau,
                "max_error": x.err,
                "lr": LR[x.kind],
            }
            for x in updates
        },
    }
    (path.parent / "complete.json").write_text(encode(info))
    print(arm, info["stats"], flush=True)


def validate():
    source = locks()
    start = read_net(PARENT).state_dict()
    records = {}
    states = {}
    for arm in NEW:
        path = folder(ARMS[arm])
        state = read_net(path).state_dict()
        states[arm] = state
        info = json.loads((path.parent / "complete.json").read_text())
        log = path.parent / "train.jsonl"
        if (
            info["source"] != source
            or info["log"] != digest(log)
            or info["weights"] != identity(path)
            or info["tensor"] != digest(path / "scratch.pt")
        ):
            raise ValueError("unverified weights")
        diff = sorted(k for k in start if not torch.equal(start[k], state[k]))
        active = ACTIVE[arm]
        if not diff or not all(
            any(k.startswith(SCOPES[a]) for a in active) for k in diff
        ):
            raise ValueError("trainable scope changed")
        logs = list(map(json.loads, log.read_text().splitlines()))
        if [(r["index"], r["kind"]) for r in logs] != [
            (i, k) for i in range(STEPS) for k in active
        ] or any(
            len(r["openings"]) != 32
            or not set(r["openings"]) <= SPLIT["train"][0]
            or not np.isfinite(r["kl"])
            for r in logs
        ):
            raise ValueError("unmatched budget")
        for k in active:
            a = [r["kl"] for r in logs if r["kind"] == k]
            info["stats"][str(k)].update(first=fmean(a[:12]), last=fmean(a[-12:]))
        records[arm] = dict(info, changed=diff)
    for name, tensor in states["joint"].items():
        other = "combat_only" if name.startswith(SCOPES[1]) else "build_only"
        if not torch.equal(tensor, states[other][name]):
            raise ValueError(("towers interfered", name))
    return {
        "parent": digest(PARENT / "scratch.pt"),
        "steps_per_tower": STEPS,
        "actors": records,
        "identical_private_tensors": True,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = locks()
    data = list(rows("train"))
    for k in NEW:
        train(k, data, source)
    OUT.write_text(encode(validate()) + "\n")
