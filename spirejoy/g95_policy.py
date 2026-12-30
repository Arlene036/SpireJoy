"""Confidence-weighted combat distillation on fresh scratch rollouts only."""

from collections import Counter
from random import Random

import numpy as np
import torch

from g26_model import batch
from g86_policy import differences, pair_loss
from g91_policy import SHARED, TRAINABLE, Transfer
from g92_policy import REPEATS, SIZE


def reliability(scores):
    x = np.asarray(scores, dtype=float)
    if x.ndim != 2 or len(x) != 3 or not np.isfinite(x).all():
        raise ValueError("invalid scores")
    if x.shape[1] < 2:
        return 0.0
    c = x - x.mean(1, keepdims=True)
    d = (c * c).sum()
    return min(1.0, float((c.sum(0) ** 2).sum() / (len(x) * d))) if d else 0.0


def stripped(r):
    return {
        k: v
        for k, v in r.items()
        if k not in ("edge", "branches", "scores95", "hard95", "fit95")
    }


def lesson(r):
    table = np.asarray(r["scores95"])
    play = np.isin(r["cls_kind"], (1, 2))
    out = stripped(r)
    if table.shape != (3, r["n_classes"]) or len(play) != r["n_classes"]:
        raise ValueError("wrong alternatives")
    out["logits"] = 0.5 * (r["logits"] + r["edge"][:, 0])
    out["consistency"] = (reliability(table), reliability(table[:, play]))
    return out


def weights(confidence, active, stable):
    w = (0.15 + 0.85 * confidence) if stable else torch.ones_like(confidence)
    norm = (w * active).sum() / active.sum().clamp_min(1)
    return w * active / norm.clamp_min(1.0e-6)


def loss(raw, teacher, mask, kind, confidence, stable):
    plays = mask & ((kind == 1) | (kind == 2))
    active = plays.sum(1) >= 2

    def terms(valid):
        x = teacher.detach().masked_fill(~valid, -1e7).log_softmax(1)
        y = raw.masked_fill(~valid, -1e7).log_softmax(1)
        return x.exp(), (x.exp() * (x - y)).sum(1)

    p, a = terms(mask)
    _, b = terms(plays)
    w = weights(confidence[:, 0], mask.any(1), stable)
    v = weights(confidence[:, 1], active, stable)
    return (a * w).mean(), (b * v * (p * plays).sum(1)).mean(), active.sum()


def pairs(net, items, stable):
    if not items:
        return None
    b, e, _, m = batch([r for r, _, _ in items])
    if e.any() or not b.is_combat.all():
        raise ValueError("assisted label")
    w = torch.zeros((len(items), m.shape[1], m.shape[1]))
    scale = weights(torch.tensor([x for _, _, x in items]), m.any(1), stable)
    for i, (r, y, _) in enumerate(items):
        n = r["n_classes"]
        w[i, :n, :n] = y * scale[i]
    return pair_loss(net(b, e), w)


class Equal(Transfer):
    stable = False

    def __init__(self, net):
        super().__init__(net)
        self.bank = []

    def learn(self, data, i):
        rows = []
        records = []
        counts = Counter(raw=0, assisted=0, pairs_raw=0, hard=0, lost_menus=0)
        for (a, u), (b, v) in zip(data[::2], data[1::2], strict=True):
            if a["raw"] != b["raw"]:
                raise ValueError("different search modes")
            counts["pairs_raw"] += int(a["raw"])
            for meta, seq in ((a, u), (b, v)):
                for r in seq:
                    if not r["is_combat"]:
                        continue
                    if "fit95" in r:
                        xs = r["fit95"]
                        y = differences(xs)
                        confidence = (
                            0.0 if any(None in x for x in xs) else reliability(xs)
                        )
                        if y is not None:
                            self.bank.append((stripped(r), y, confidence))
                        records.append(
                            {
                                "hero": meta["hero"],
                                "kind": meta["kind"],
                                "seed": meta["opening"],
                                "values": meta["probe95"],
                                "confidence": confidence,
                                "live": y is not None,
                            }
                        )
                    if meta["raw"] == ("scores95" in r) or meta["raw"] == ("edge" in r):
                        raise ValueError("wrong search type")
                    counts["raw" if meta["raw"] else "assisted"] += 1
                    if not meta["raw"]:
                        counts["lost_menus"] += int(not r["solved89"])
                        x = lesson(r)
                        rows.append(x)
                        if r["hard95"]:
                            counts["hard"] += 1
                            rows.append(x)
        if not rows or len(records) != 4:
            raise ValueError("incomplete training")
        rng = Random(89000 + i)
        net = self.net
        frozen = {
            k: p.detach().clone()
            for k, p in net.named_parameters()
            if not k.startswith(TRAINABLE)
        }
        shared = {
            k: p.detach().clone()
            for k, p in net.named_parameters()
            if k.startswith(SHARED)
        }
        net.zero_grad(set_to_none=True)
        fits, card, extra = [], [], []
        opportunities = 0
        for j in range(REPEATS):
            group = rng.sample(rows, min(SIZE, len(rows)))
            b, e, z, mask = batch(group)
            if e.any() or not b.is_combat.all():
                raise ValueError("not combat")
            w = torch.tensor([x["consistency"] for x in group])
            self.opt.zero_grad(set_to_none=True)
            basic, conditional, n = loss(net(b, e), z, mask, b.cls_kind, w, self.stable)
            value = basic + conditional
            if j % 4 == 3:
                term = pairs(
                    net, rng.sample(self.bank, min(16, len(self.bank))), self.stable
                )
                if term is not None:
                    value = value + 0.10 * term
                    extra.append(float(term.detach()))
            value.backward(inputs=self.params)
            torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
            self.opt.step()
            fits.append(float(value.detach()))
            card.append(float(conditional.detach()))
            opportunities += int(n)
        if any(
            not torch.equal(frozen[k], p)
            for k, p in net.named_parameters()
            if k in frozen
        ):
            raise ValueError("build changed")
        net.zero_grad(set_to_none=True)
        changes = {
            k: float((p.detach() - shared[k]).norm())
            for k, p in net.named_parameters()
            if k in shared
        }
        if min(changes["base.ids.weight"], changes["base.blocks.0.qkv.weight"]) <= 0:
            raise ValueError("inactive encoder")
        return dict(
            counts,
            eligible=counts["assisted"],
            pool=len(rows),
            stable=self.stable,
            confidence=np.mean([r["consistency"] for r in rows], 0).tolist(),
            loss=fits,
            conditional=card,
            opportunities=opportunities,
            shared_delta=changes,
            records=records,
            bank=len(self.bank),
            extra=extra,
        )


class Stable(Equal):
    stable = True
