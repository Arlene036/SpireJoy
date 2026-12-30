"""Sample search targets from both won and lost battles. Keep PPO labels intact."""

from random import Random

import torch

from g26_model import batch
from g91_policy import SHARED, TRAINABLE, Transfer
from g92_policy import REPEATS, SIZE, losses


class AllFights(Transfer):
    def learn(self, data, i):
        rows = []
        counts = {"raw": 0, "assisted": 0, "pairs_raw": 0, "lost_menus": 0}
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
                if not a["raw"]:
                    counts["lost_menus"] += int(not r["solved89"])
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
