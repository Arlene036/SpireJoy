"""Counterfactual label and search diagnostics. Read only, never part of training."""

import numpy as np

from g65_panel import paired
from g84_policy import target
from g89_policy import advantage


def labels(item, include_win):
    """Use the same three held streams as the card and order auxiliary losses."""
    kinds = item["kinds"]
    matrix = np.asarray(item["values"]).reshape(4, len(kinds), 6)
    options = [
        {
            "streams": [
                {"joy": float(r[1]), "won": int(r[0]) if include_win else 0}
                for r in matrix[:, i]
            ]
        }
        for i in range(len(kinds))
    ]
    take = [o for o, k in zip(options, kinds, strict=True) if k == 17]
    card = target(take)
    skip = advantage({"n_classes": len(kinds), "cls_kind": kinds, "branches": options})
    return card, int(np.sign(skip or 0))


def influence(batches, hero):
    rows = [r for b in batches for r in b["outcomes"] if r["hero"] == hero]
    data = {
        "menus": len(rows),
        "eligible": 0,
        "new_or_lost": 0,
        "changed": 0,
        "top_disjoint": 0,
        "stop_sign": 0,
        "stop_flipped": 0,
    }
    unique = set()
    for item in rows:
        a, s = labels(item, False)
        b, t = labels(item, True)
        data["stop_sign"] += int(s != t)
        data["stop_flipped"] += int(s * t < 0)
        data["eligible"] += int(b is not None)
        if (a is None) != (b is None):
            data["new_or_lost"] += 1
        elif a is None or float((a - b).abs().sum()) <= 1e-6:
            continue
        else:
            data["top_disjoint"] += int(not ((a == a.max()) & (b == b.max())).any())
        unique.add(item["opening"])
        data["changed"] += 1
    return dict(data, openings=len(unique))


def crossed(by, metric):
    """Paired effects in the four combat-policy cells, per independent unit."""
    raw, rank, mass, both = [
        np.asarray([r[metric] for r in by[k]], dtype=float)
        for k in ("full_net", "rank", "family", "full")
    ]
    return {
        "rank": paired((rank - raw + both - mass) / 2),
        "family": paired((mass - raw + both - rank) / 2),
        "interaction": paired(both - mass - rank + raw),
    }


def exposure(history, plan):
    """Separate paired trajectory wins from exhaustive branch wins and count reused roots."""
    wins = {}
    by_slot = {}
    starts = 0
    for batch, roots in zip(history, plan, strict=True):
        for name, counts in batch["forks"].items():
            hero, slot = name.split("/")
            ids = [s for h, s, k, *_ in roots if (h, k) == (hero, slot)]
            if len(ids) != counts["pairs"]:
                raise ValueError("training root mismatch")
            starts += 2 * len(ids)
            n = counts["wins"]
            if n:
                if len(ids) != 1 or n > 2:
                    raise ValueError("ambiguous paired win")
                key = (hero, ids[0])
                wins[key] = wins.get(key, 0) + n
                by_slot[name] = by_slot.get(name, 0) + n
    return {
        "starts": starts,
        "wins": sum(wins.values()),
        "unique": len(wins),
        "counts": sorted(wins.values(), reverse=True),
        "source_slots": by_slot,
    }
