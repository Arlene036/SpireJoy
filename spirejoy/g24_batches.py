"""Nested rankings. Only voluntary choices from the matched on-policy archive enter PPO."""

import json
from collections import Counter

import numpy as np

from g15_model import predict
from g21_batches import pack
from g21_collect import ROLES, TRAIN, digest
from g22_reward import SCORES, scores
from g23_batches import data as on_policy
from g24_data import Joy17RewardModel, groups, label, validate
from g24_sample import BASE, DATA, OUT, ROOT, SAMPLES
from v9_data import decode

COLUMNS = {"guide": 2, "random": 2, "win": 0}


def preference(wins, quality, observed):
    """Two weights per ordered pair. Never impute quality between unequal outcomes."""
    w, q, b = map(np.asarray, (wins, quality, observed))
    if (
        w.ndim != 1
        or len(w) < 2
        or w.shape != q.shape
        or w.shape != b.shape
        or not np.isin(b, [0, 1]).all()
    ):
        raise ValueError("invalid observation")
    pairs = np.stack(
        (
            np.maximum(0, w[:, None] - w[None, :]),
            np.maximum(0, q[:, None] - q[None, :]) * np.outer(b, b),
        )
    )
    return pairs / (len(w) * (len(w) - 1))


def targets(receipts, ref, slot):
    roots, sub = [], {}
    for parent, locations, branches in receipts:
        greedy = scores(parent, ref)
        mix = greedy[0]
        if locations:
            idx, ys = branches[str(locations[slot])]
            x = scores(ys, ref)
            mix = 0.5 * (mix + x[:, 0].mean())
            sub[idx] = preference(x[:, 0], x[:, 2], x[:, 0]) / len(receipts)
        roots.append([mix, greedy[2], greedy[0]])
    return preference(*np.array(roots).T), sub


def weights(entries, quality_share):
    """Equal hero mass within each stage and separate budgets for W and quality."""
    if not 0 <= quality_share <= 1:
        raise ValueError("invalid share")
    denominator = np.array(
        [
            sum(
                (v.sum((1, 2)) for ((h, _), _), v in entries.items() if h == i),
                start=np.zeros(2),
            )
            for i in range(2)
        ]
    )
    shares = np.array([1 - quality_share, quality_share])
    if np.any((denominator <= 0) & (shares > 0)):
        raise ValueError("empty contrast")
    coeff = (
        np.divide(
            shares, denominator, out=np.zeros_like(denominator), where=denominator > 0
        )
        / 4
    )
    result = {k: np.einsum("i,ijk->jk", coeff[k[0][0]], v) for k, v in entries.items()}
    if not np.isclose(sum(w.sum() for w in result.values()), 0.5):
        raise ValueError("stage weights")
    return result, {
        "menus": len(entries),
        "informative": sum(int(w.any()) for w in result.values()),
        "contrast_mass": denominator.tolist(),
        "quality_share": quality_share,
    }


def levels(net, k, small):
    ref = json.loads(SCORES.read_text())
    slot = int(k != "random")
    if small:
        judge = Joy17RewardModel()
        cfg = json.loads((ROOT / BASE / "relation.json").read_text())
        base = json.loads((SAMPLES / "greedy.json").read_text())
    else:
        validate()
        records = json.loads((OUT / "returns.json").read_text())
        locks = json.loads((OUT / "inputs.json").read_text())
    first, second, menus, observed = {}, {}, {}, {}
    items = []
    for s in small or TRAIN:
        for h, hero in enumerate(ROLES):
            tag = f"{hero}-{s}"
            file = DATA / (tag + ".gz")
            if small:
                r, _ = label(file, base[tag], judge, cfg)
            else:
                if locks[tag] != [
                    digest(file.with_suffix(ext)) for ext in (".gz", ".tail", ".json")
                ]:
                    raise ValueError("input changed")
                r = records[tag]
            # Keep nested observations disjoint from the parent and sampled suffix IDs.
            key = (h, s + 10**9)
            for i, path in r.items():
                result, subset = targets(path, ref[hero], slot)
                first[(h, s), int(i)] = result
                for idx, q in subset.items():
                    second[key, idx] = q
            for _, _, _, ds, sub in groups(file):
                if ds:
                    p, y, _ = sub[ds[slot]]
                    menus[key, p[-1]] = (y[1], p[2], p[0])
            for row in decode(file.with_suffix(".tail")):
                rid = key, row["index"]
                if rid in second:
                    observed[rid] = row["logits"]
                    items.append(
                        {
                            "key": key,
                            "raw": row,
                            "adv": 0.0,
                            "bias": np.zeros_like(row["logits"]),
                            "route": 0,
                            "weight": 0.0,
                        }
                    )
    if not (observed.keys() == second.keys() == menus.keys()) or len(items) != len(
        second
    ):
        raise ValueError("observations missing or reused")
    stage = pack(net, items, menus)
    share = 0 if k == "win" else 0.7
    wr, ir = weights(first, share)
    ws, iss = weights(second, share)
    return stage, wr, ws, observed, {"root": ir, "follow": iss}


def data(net, k, small):
    natural, suffix, _, stats = on_policy(net, "win" if k == "win" else "guide", small)
    suffix = [b for b in suffix if b["route"] == 2]
    for h in stats:
        stats[h]["suffix"][:2] = [0, 0]
    for b in natural:
        if b["route"] != 2:
            b["weight"] *= 2
    for r in range(3):
        if not np.isclose(
            sum(float(b["weight"].sum()) for b in natural + suffix if b["route"] == r),
            1,
        ):
            raise ValueError("route imbalance")
    return natural, suffix, levels(net, k, small), stats


def ranks(net, natural, route, streams, col):
    import torch

    from loom_net import forward

    stage, wr, ws, observed, info = streams
    root = [b for b in natural if b["route"] == 0]
    errors = []
    for batches, weights_ in [(root, wr), (stage, ws)]:
        used = Counter()
        with torch.no_grad():
            for b in batches:
                raw = forward(net, b)[0]
                routed = route(b)
                b["initial"] = raw
                b["full_initial"] = predict(net, routed, raw)
                n, m = raw.shape
                matrix = raw.new_zeros((n, m, m))
                if batches is stage:
                    b["nested24"] = True
                    greedy = predict(net, routed, raw, greedy=True) * b["temp"][:, None]
                for j, key in enumerate(b["ids"]):
                    if key not in weights_:
                        continue
                    used[key] += 1
                    w = weights_[key]
                    width = int(b["legal"][j].sum())
                    if w.shape != (width, width):
                        raise ValueError("padded comparison")
                    matrix[j, :width, :width] = torch.as_tensor(w)
                    if batches is stage:
                        errors.append(
                            float(
                                np.max(
                                    np.abs(greedy[j, :width].numpy() - observed[key])
                                )
                            )
                        )
                b["pref"] = True if matrix.any() else None
                b["rank_weight"] = matrix
        if set(used) != weights_.keys() or max(used.values()) != 1:
            raise ValueError("missing or repeated comparison")
    info["max_logit_error"] = max(errors)
    if (
        len(errors) != len(ws)
        or max(errors) > 0.003
        or (col == 0) != (info["root"]["quality_share"] == 0)
    ):
        raise ValueError(("nested parity", info))
    return root + stage, info
