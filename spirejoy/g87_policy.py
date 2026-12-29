"""In a combat menu, learn the net signed advantage across paired self-play streams."""

from collections import Counter
from random import Random

import torch

from g83_policy import update
from g85_policy import examples
from g86_policy import Gradients, differences

ACTIVE = {"middle": ("combat",), "full": ("combat",), "binary": ()}


def weights(trials):
    valid = [q for q in trials if None not in q]
    if not valid:
        return None
    y = torch.tensor(valid, dtype=torch.float)
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("nonbinary label")
    delta = y.sum(0)
    pairs = (delta[:, None] - delta[None, :]).clamp_min(0)
    return pairs / pairs.sum() if pairs.any() else None


def labels(data, arm, i):
    group, freq = [], {}
    for meta, rows in data:
        if "paired" not in meta:
            continue
        trials = meta["paired"]
        r = rows[0]
        n = r["n_classes"]
        room = "monster" if meta["kind"] == "lead2" and i % 2 else "elite"
        if (
            meta["room"] != room
            or len(trials) != 4
            or not r["is_combat"]
            or any(len(q) != n for q in trials)
            or trials[0] != [x["streams"][0]["next_clear"] for x in r["branches"]]
        ):
            raise ValueError("different root")
        w0, net = weights(trials[:1]), weights(trials)
        raw = differences(trials)
        w = net if arm == "full" else w0
        counts = freq.setdefault(
            meta["hero"] + "/" + meta["kind"] + "/" + room, Counter()
        )
        counts.update(
            menus=1,
            options=n,
            streams=4,
            extra_attempts=3 * n,
            missing=sum(None in q for q in trials),
            informative=int(w is not None),
            first=int(w0 is not None),
            pooled=int(net is not None),
            any_split=int(raw is not None),
            conflicts=int(raw is not None and ((raw > 0) & (raw.T > 0)).any()),
        )
        if w0 is not None:
            j, k = torch.where(w0 > 0)
            for q in trials[1:]:
                if None in q:
                    continue
                y = torch.tensor(q)
                d = y[j] - y[k]
                counts.update(
                    same=int((d > 0).sum()),
                    reverse=int((d < 0).sum()),
                    tie=int((d == 0).sum()),
                )
        if w is not None:
            group.append(
                ({k: v for k, v in r.items() if k not in ("branches", "edge")}, w)
            )
    if len(freq) != 4 or any(x["menus"] != 1 for x in freq.values()):
        raise ValueError("missing combat positions")
    return group, freq


def joint(net, opt, data, anchor, memory, i, arm):
    group, freq = labels(data, arm, i)
    if arm == "binary":
        stats = update(net, opt, data, "win", anchor)
    else:
        current = list(examples(data, False))
        old = memory.setdefault("cards", [])
        past = Random(8400 + i).sample(old, min(22, len(old)))
        history = memory.setdefault("combat", [])
        menus = group + Random(8600 + i).sample(history, min(16, len(history)))
        history.extend(group)
        learner = Gradients(net, opt, current + past, {"combat": menus})
        stats = update(net, learner, data, "strict", anchor)
        old.extend(current)
        stats["replay"] = {
            "new": len(current),
            "old": len(past),
            "total": len(old),
            "ce": learner.losses[: stats["steps"]],
        }
        stats["aux86"] = {
            "combat": {
                "new": len(group),
                "used": len(menus),
                "loss": learner.history["combat"][: stats["steps"]],
            }
        }
    stats["availability"] = freq
    return stats
