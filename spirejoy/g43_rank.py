"""Reduce complete, paired simulations into PPO returns and menu-local preferences."""

from collections import Counter

import torch
from torch.nn.functional import softplus

from g26_model import batch
from g37_credit import adjust
from g43_design import assisted
from joyrm.scratch27 import reward


def compare(q):
    if q.ndim != 2 or q.shape[0] != 4 or q.shape[1] < 2 or not torch.isfinite(q).all():
        raise ValueError("need four full return vectors")
    return ((q[:, :, None] - q[:, None, :]) > 1e-9).all(0).nonzero()


def targets(data, arm):
    main = []
    pref = []
    counts = Counter()
    phase = "win" if arm == "victory" else "joint"
    a = float(assisted(arm))
    for (rec, rows), _, _, _ in data:
        natural = []
        for r in rows:
            if "trials" not in r:
                natural.append(r)
                continue
            t = r["trials"]
            n = r["n_classes"]
            if len(t) != 4 or any(len(v) != n for v in t) or "edge" not in r:
                raise ValueError("missing trial or action")
            trials = [[adjust(g, a) for g in v] for v in t]
            mean = [
                {
                    k: sum(v[k] for v in col) / 4
                    for k in ("joy", "won", "acts", "cleared")
                }
                for col in zip(*trials, strict=True)
            ]
            natural.append(dict(r, branches=mean))
            q = torch.tensor(
                [[reward(g, phase) for g in v] for v in trials], dtype=torch.float64
            )
            pairs = compare(q)
            p = torch.as_tensor(r["logits"].copy()).double().softmax(0)
            if len(pairs):
                pref.append((r, pairs))
                lo = p[pairs[:, 0]] < 0.01
                counts.update(
                    rare_better=int(lo.sum()),
                    opposed=int((p[pairs[:, 0]] < p[pairs[:, 1]]).sum()),
                )
            counts.update(
                menus=1,
                candidates=n,
                rollouts=4 * n,
                won=sum(v["won"] for row in t for v in row),
                pairs=len(pairs),
                possible=n * (n - 1) // 2,
                rank_menus=int(len(pairs) > 0),
            )
        main.append((adjust(rec, a), natural))
    rank_batch = None
    if pref:
        opts, pairs = zip(*pref, strict=True)
        b, e, z, mask = batch(opts)
        ix = torch.cat(
            [torch.nn.functional.pad(u, (1, 0), value=i) for i, u in enumerate(pairs)]
        ).T
        w = torch.cat([torch.full((len(u),), 1 / (len(u) * len(pairs))) for u in pairs])
        rank_batch = (b, e, z, mask, ix, w)
    return main, rank_batch, counts


def loss(z, ix, w):
    i, win, lose = ix
    return (w * softplus(z[i, lose] - z[i, win])).sum()
