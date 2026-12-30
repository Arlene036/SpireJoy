"""Paired self-play survival evidence, independent of terminal JoyRM."""

from collections import Counter
from random import Random
from unittest.mock import patch

import torch

import g86_policy
import g89_policy


def preference(branches, act):
    if (
        act not in (1, 2, 3)
        or len(branches) < 2
        or any(len(x["streams"]) != 4 for x in branches)
    ):
        raise ValueError("invalid fork layout")
    trials = []
    for stream in range(1, 4):
        xs = [x["streams"][stream] for x in branches]
        if any(x["next_clear"] is None for x in xs):
            continue
        trials.append(
            [
                0.5 * (x["local"] + (x["won"] if act == 3 else int(x["acts"] >= act)))
                for x in xs
            ]
        )
    if len(trials) < 2:
        return None, len(trials)
    y = torch.tensor(trials, dtype=torch.float64)
    if not ((y >= 0) & (y <= 1)).all():
        raise ValueError("unbounded survival target")
    gaps = y[:, :, None] - y[:, None, :]
    w = torch.where((gaps > 1e-8).sum(0) >= 2, gaps.mean(0), 0.0)
    w = torch.where(w > 1e-8, w, 0.0)
    return ((w / w.sum()).float() if w.any() else None), len(trials)


def evidence(data):
    items = []
    counts = {}
    for meta, rows in data:
        for r in rows:
            if r["dtype"] != 10 or "branches" not in r:
                continue
            if len(r["branches"]) != r["n_classes"]:
                raise ValueError("incomplete menu")
            act = meta["outcomes"]["act"]
            w, n = preference(r["branches"], act)
            c = counts.setdefault(f"{meta['hero']}/{act}", Counter())
            c.update(menus=1, valid=n, missing=3 - n, informative=int(w is not None))
            if w is not None:
                items.append(
                    ({k: v for k, v in r.items() if k not in ("branches", "edge")}, w)
                )
    return items, counts


def joint(net, opt, data, anchor, memory, i, arm, records):
    items, counts = evidence(data)
    old = memory.setdefault("survival", [])
    replay = Random(93000 + i).sample(old, min(16, len(old)))
    logs = []

    class Both(g89_policy.Ordering):
        def __init__(self, net, opt, cards, groups, *, stops):
            super().__init__(
                net, opt, cards, {**groups, "draft": items + replay}, stops=stops
            )
            logs.append(self.history["draft"])

    with (
        patch.object(g89_policy, "Ordering", Both),
        patch.dict(g86_policy.WEIGHT, {"draft": 0.10}),
    ):
        stats = g89_policy.joint(net, opt, data, anchor, memory, i, arm, records)
    old.extend(items)
    stats["survival"] = {
        "counts": counts,
        "new": len(items),
        "past": len(replay),
        "loss": logs[0][: stats["steps"]],
    }
    return stats
