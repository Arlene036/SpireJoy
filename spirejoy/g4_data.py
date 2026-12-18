"""Same opening data for every arm. Counterfactual suffixes only supervise a ranking."""

import json
from collections import Counter
from functools import lru_cache

import numpy as np

from effect_rules import load_vocab
from g4_collect import DIR, REPS, choose, signature, verified
from joyrm.joy16 import Joy16RewardModel
from kg_fit import ROUTES, batches, rows_for
from kg_run import ROLES, TRAIN, check, inputs, read


@lru_cache
def vocabulary():
    return load_vocab()


def triples(deck, candidates, links, rng):
    """The shuffled contrast permutes the same sources within the same menu."""
    keys = list(deck)
    perm = rng.permutation(len(keys))
    for target, pos in candidates:
        pos_ids = [i for i, k in enumerate(keys) if target in links[k]]
        neg_ids = [i for i, k in enumerate(keys) if target not in links[k]]
        if not pos_ids or not neg_ids:
            continue
        # One contrast per candidate, avoid overweighting long decks.
        i, j = int(rng.choice(pos_ids)), int(rng.choice(neg_ids))
        yield (
            (
                pos,
                deck[keys[i]],
                deck[keys[j]],
                deck[keys[perm[i]]],
                deck[keys[perm[j]]],
            ),
            (keys[i], target),
        )


@lru_cache
def neighborhoods():
    return {
        k: {t for group in groups for t in group}
        for k, groups in inputs()["sources"].items()
        if any(groups)
    }


def edges(x, rng):
    from v8_model import N

    col = x["cat"][:, N.C.XC["X_ID_MAIN"]]
    deck = {}
    for i in np.flatnonzero(x["sec"] == N.C.SEC["DECK"]):
        key = vocabulary().get(int(col[i]), (None, None))[1]
        if key in neighborhoods():
            deck.setdefault(key, int(i))
    offers = []
    for kind, i in zip(x["cls_kind"], x["cls_tok"], strict=True):
        t = inputs()["targets"].get(str(col[i]))
        if kind == 17 and t:
            offers.append((t, int(i)))
    return triples(deck, offers, neighborhoods(), rng)


def attach(model, items):
    import torch

    from v8_model import N

    parts = batches(model, items)
    records = iter(sorted(items, key=lambda u: (u["route"], u["raw"]["n_tok"])))
    ex, meta = [], []
    for b in parts:
        b["ids"] = []
        for i, t in enumerate(b["action"].tolist()):
            u = next(records)
            x = u["raw"]
            visible = N.C.student_mask(x)
            remap = visible.cumsum() - 1
            if (
                x["a"] != t
                or b["route"] != u["route"]
                or not np.array_equal(
                    b["at"][i, 1 : x["n_classes"] + 1].numpy(), remap[x["cls_tok"]]
                )
            ):
                raise ValueError("token alignment")
            b["ids"].append((u["key"], x["index"]))
            if not b["route"]:
                rng = np.random.default_rng([*u["key"], x["index"], 4118])
                for positions, pair in edges(x, rng):
                    if not visible[list(positions)].all():
                        raise ValueError("hidden graph input")
                    ex.append(b["x"][i, remap[list(positions)]])
                    meta.append((u["key"][0], pair))
    if next(records, None) is not None:
        raise ValueError("unmatched input")
    return parts, (torch.stack(ex), meta)


def load(net):
    judge = Joy16RewardModel()
    src = check("parent", 0, True)
    logs = {h: Counter() for h in ROLES}
    pay, items = {}, []
    for h, hero in enumerate(ROLES):
        for s in TRAIN:
            views, r, count = rows_for(src, hero, s, 0, judge)
            pay[h, s] = [float(r > 0), r]
            logs[hero].update(full=1, wins=int(r > 0), draw_checks=count)
            for k, cap in enumerate([None, 12, 24]):
                rng = np.random.default_rng([h, s, k, 103])
                for i in rng.choice(
                    len(views[k]),
                    min(cap or len(views[k]), len(views[k])),
                    replace=False,
                ):
                    x, bias = views[k][i]
                    items.append(
                        {"raw": x, "bias": bias, "route": k, "adv": 0.0, "key": (h, s)}
                    )
                    logs[hero][ROUTES[k]] += 1
    for u in items:
        u["weight"] = 0.5 / logs[ROLES[u["key"][0]]][ROUTES[u["route"]]]
    return *attach(net, items), pay, logs


def suffixes(logs):
    if json.loads((DIR / "config.json").read_text()) != signature():
        raise ValueError("collection inputs changed")
    base = check("parent", 0, True)
    judge = Joy16RewardModel()
    labels = {}
    for h, role in enumerate(ROLES):
        for s in TRAIN:
            name = f"{role}-{s}.gz"
            (g,) = read(base / name)
            menu = choose(role, s, g)
            rows = verified(g, menu, read(DIR / name))
            outcomes = []
            for q in rows:
                q.pop("kg", None)
                q.pop("fork")
                outcomes.append([float(q["won"]), judge.evaluate(q)["reward"]])
            y = np.array(outcomes).reshape(REPS, len(menu[2]), 2).mean(0)
            labels[(h, s), menu[-1]] = y
            logs[role].update(
                menus=1,
                options=len(y),
                suffixes=len(rows),
                win_ties=int(np.ptp(y[:, 0]) == 0),
                joy_ties=int(np.ptp(y[:, 1]) == 0),
            )
    return labels


def targets(parts, pay, labels, column):
    import torch

    ys = np.array([[pay[h, s][column] for s in TRAIN] for h in range(2)])
    diff = (ys - ys.mean(1, keepdims=True)) * len(TRAIN) / (len(TRAIN) - 1)
    rms = np.zeros((3, 2))
    denom = seen = 0
    for b in parts:
        n = len(b["ids"])
        pref = torch.zeros(n, b["legal"].shape[1], b["legal"].shape[1])
        for i, (key, index) in enumerate(b["ids"]):
            h, s = key
            b["adv"][i] = float(diff[h, s - TRAIN.start])
            rms[b["route"], h] += float(2 * b["weight"][i] * b["adv"][i] ** 2)
            if (key, index) in labels:
                y = labels[key, index][:, column]
                if b["route"] or b["legal"][i].sum() != len(y):
                    raise ValueError("lost fork option")
                d = (y[:, None] - y[None, :]).clip(min=0)
                pref[i, : len(y), : len(y)] = torch.as_tensor(d)
                seen += 1
                denom += d.sum()
        b["pref"] = pref if pref.any() else None
    if seen != len(labels) or denom <= 0:
        raise ValueError("incomplete ranking")
    for b in parts:
        for i, ((h, _), _) in enumerate(b["ids"]):
            b["adv"][i] /= max(1e-6, float(rms[b["route"], h] ** 0.5))
        if b["pref"] is not None:
            b["pref"] /= float(denom)
