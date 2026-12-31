"""Train state critics and reuse completed fights for bounded actor updates."""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import g102_train as trainer
from g26_model import batch
from g92_policy import Practice, losses
from g102_schedule import schedule
from g106_bank import HEROES, manifest, target
from g106_train import REPLAY, draw, extract, original_route
from g106_train import sources as fixed
from g108_labels import BASE, LABELS, read
from g108_play import TEST
from v8_collect import digest
from v9_data import decode

NEW = ("local", "full")


def sources(k):
    if k not in NEW:
        raise ValueError(k)
    return fixed("full") | {
        str(p): digest(Path(p))
        for p in (
            LABELS,
            "g108_labels.py",
            "g108_play.py",
            "g108_train.py",
            "GRAPH108_PLAN.md",
            "joyrm/scratch27.py",
            "v9_score.py",
        )
    }


def archive():
    labels = read()
    groups = defaultdict(list)
    for meta in manifest(False):
        stream = meta["stream"]
        outcomes = labels.pop(stream)
        taken = {
            r["index"]: r["a"]
            for r in decode(target(stream))
            if r["is_combat"] and r["n_classes"] > 1
        }
        for r, act, _, win, idx in extract(meta):
            y = outcomes[idx]
            if y is not None and (
                y[0] != win or len(y) != 4 or not all(0 <= v <= 1 for v in y)
            ):
                raise ValueError("bad local feedback")
            # Keep previous replay order and mask, even for a censored outcome.
            groups[meta["hero"], act > 1].append((r, (win, y, taken.pop(r["index"]))))
        if taken:
            raise ValueError("unused teacher action")
    if labels or set(groups) != {(h, a) for h in HEROES for a in (True, False)}:
        raise ValueError("bad archive")
    return list(groups.values())


def with_state(net, b, e):
    states = []
    handle = net.base.head_combat.register_forward_pre_hook(
        lambda _, args: states.append(args[1])
    )
    try:
        z = net(b, e)
    finally:
        handle.remove()
    (s,) = states
    if s.ndim != 2 or s.shape != (len(z), 32):
        raise ValueError("wrong context")
    return z, s


def auxiliary(raw, mask, pred, y, a, resources):
    if not mask.gather(1, a[:, None]).all():
        raise ValueError("illegal sample")
    delta = y - pred.detach().sigmoid()
    margin = delta[:, 0]
    bce = F.binary_cross_entropy_with_logits(pred, y, reduction="none")
    clear = bce[:, 0].mean()
    if resources:
        margin = margin + delta[:, 1:].mean(1)
    links = bce[:, 1:].mean() if resources else clear * 0
    w = (2 * margin).exp().clamp(0.25, 4)
    w = w / w.mean()
    action = (
        w * F.cross_entropy(raw.masked_fill(~mask, -1e7), a, reduction="none")
    ).mean()
    return clear, links, action, w


class Feedback(Practice):
    def __init__(self, net):
        super().__init__(net)
        self.critic = nn.Linear(32, 4)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)
        self.opt.add_param_group({"params": self.critic.parameters()})

    def learn(self, data, i):
        report = super().learn(data, i)
        rng = Random(10692000 + i)
        groups = self.pool
        loss, stats, seen = [], Counter(), set()
        metrics = []
        params = self.params + list(self.critic.parameters())
        for _ in range(REPLAY):
            samples = draw(groups, rng)
            stats.update(v[0] for _, v in samples)
            seen.update(id(r) for r, _ in samples)
            b, e, z, m = batch([r for r, _ in samples])
            if e.any() or not b.is_combat.all():
                raise ValueError("unexpected replay input")
            self.opt.zero_grad(set_to_none=True)
            raw, state = with_state(self.net, b, e)
            base, card, _ = losses(raw, z, m, b.cls_kind)
            ix = [j for j, (_, (_, v, _)) in enumerate(samples) if v is not None]
            total = base + card
            if ix:
                y = torch.tensor([samples[j][1][1] for j in ix], dtype=torch.float32)
                a = torch.tensor([samples[j][1][2] for j in ix])
                pred = self.critic(state[ix])
                clear, links, action, w = auxiliary(
                    raw[ix], m[ix], pred, y, a, self.key == "full"
                )
                total = total + 0.25 * (clear + links + action)
                metrics.append(
                    [
                        len(ix),
                        clear.item(),
                        links.item(),
                        action.item(),
                        w.std(unbiased=False).item(),
                    ]
                )
            total.backward(inputs=params)
            torch.nn.utils.clip_grad_norm_(params, 0.5, error_if_nonfinite=True)
            self.opt.step()
            loss.append((base + card).item())
        self.net.zero_grad(set_to_none=True)
        report["practice106"] = {
            "updates": len(loss),
            "loss": mean(loss),
            "defeat": stats[0],
            "clear": stats[1],
            "unique": len(seen),
            "pool_sizes": [len(g) for g in groups],
        }
        p = BASE / self.key / "critic.pt"
        torch.save(self.critic.state_dict(), p)
        n, bc, br, ac, sw = zip(*metrics, strict=True)
        report["feedback108"] = {
            "n": sum(n),
            "clear_bce": mean(bc),
            "resources_bce": mean(br),
            "actor": mean(ac),
            "weight_std": mean(sw),
            "critic": digest(p),
        }
        return report


def fit(k, n):
    if k not in NEW:
        raise ValueError(k)
    with (
        patch.multiple(Feedback, pool=archive(), key=k, create=True),
        patch.multiple(
            trainer,
            BASE=BASE,
            TEST=TEST,
            NEW=NEW,
            route=lambda e, _: original_route(e, "full"),
            schedule=lambda _: schedule("full"),
            Practice=Feedback,
            sources=sources,
        ),
    ):
        trainer.run(k, n)


if __name__ == "__main__":
    fit(sys.argv[1], int(sys.argv[2]))
