"""Self-distillation of all actions and the conditional ranking of legal plays."""

from random import Random

import torch

from g26_model import batch
from g91_policy import SHARED, TRAINABLE, Transfer

REPEATS = 48
SIZE = 64


def losses(raw, teacher, mask, kind):
    """KL over all legal options plus a second view given a card play."""
    plays = mask & ((kind == 1) | (kind == 2))
    eligible = plays.sum(1) >= 2

    def logp(z, active):
        return z.masked_fill(~active, -1.0e7).log_softmax(1)

    p = logp(teacher.detach(), mask)
    original = (p.exp() * (p - logp(raw, mask))).sum(1).mean()
    weight = (p.exp() * plays).sum(1) * eligible
    # Empty rows receive no weight. The finite mask avoids inf-inf.
    q = logp(teacher.detach(), plays)
    extra = (q.exp() * (q - logp(raw, plays))).sum(1)
    return original, (extra * weight).mean(), eligible.sum()


class Practice(Transfer):
    def learn(self, data, i):
        rows = []
        counts = {"raw": 0, "assisted": 0, "pairs_raw": 0}
        for (a, u), (b, v) in zip(data[::2], data[1::2], strict=True):
            if a["raw"] != b["raw"]:
                raise ValueError("different arms")
            counts["pairs_raw"] += int(a["raw"])
            for r in u + v:
                if not r["is_combat"]:
                    continue
                if a["raw"] == ("edge" in r) or a["raw"] == ("solved89" in r):
                    raise ValueError("incorrect context")
                counts["raw" if a["raw"] else "assisted"] += 1
                if not a["raw"] and r["solved89"]:
                    rows.append(
                        {k: v for k, v in r.items() if k not in ("edge", "branches")}
                    )
        if not rows:
            raise ValueError("no search distribution")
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
        fits = []
        card = []
        opportunities = 0
        for _ in range(REPEATS):
            b, e, z, mask = batch(rng.sample(rows, min(SIZE, len(rows))))
            if e.any() or not b.is_combat.all():
                raise ValueError("not a raw combat batch")
            self.opt.zero_grad(set_to_none=True)
            old, extra, n = losses(net(b, e), z, mask, b.cls_kind)
            loss = old + extra
            loss.backward(inputs=self.params)
            torch.nn.utils.clip_grad_norm_(self.params, 0.5, error_if_nonfinite=True)
            self.opt.step()
            fits.append(float(loss.detach()))
            card.append(float(extra.detach()))
            opportunities += int(n)
        if any(
            not torch.equal(frozen[k], p)
            for k, p in net.named_parameters()
            if k in frozen
        ):
            raise ValueError("unexpected build change")
        net.zero_grad(set_to_none=True)
        changes = {
            k: float((p.detach() - shared[k]).norm())
            for k, p in net.named_parameters()
            if k in shared
        }
        if min(changes["base.ids.weight"], changes["base.blocks.0.qkv.weight"]) <= 0:
            raise ValueError("shared weights unchanged")
        return dict(
            counts,
            eligible=len(rows),
            loss=fits,
            conditional=card,
            opportunities=opportunities,
            shared_delta=changes,
        )
