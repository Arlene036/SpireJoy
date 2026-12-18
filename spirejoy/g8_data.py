"""Audit explored rollouts, score terminal play only, keep forks separate from PPO."""

import json
import time
from collections import Counter

import numpy as np

from g7_fit import attach, features
from g8_collect import DATA, EPS, OUT, ROLES, TRAIN, manifest, read, verify
from joyrm.joy16 import Joy16RewardModel
from kg_fit import ROUTES, batches
from prism_cache import draw, stream
from v9_data import decode


def mix(z, epsilon=EPS):
    t = np.array(z, np.float32) / 1.5
    p = np.exp(t.astype(np.float64) - t.max())
    return np.log((1 - epsilon) * p / p.sum() + epsilon / len(p)).astype(np.float32)


def views(g, hero, s, path, counts):
    rng = stream(s ^ (0x9ABA60F if hero == "Silent" else 0x1EDC344))
    ticks = [next(rng) for _ in range(g["end"])]
    menus = {}
    for (act, _, offers, c, i), (j, deck, _, raw, x, z) in zip(
        g["picks"], g["kg"], strict=True
    ):
        p = mix(z)
        if (
            i != j
            or j in menus
            or not np.allclose(x, features(deck, offers, act), atol=1e-6, rtol=0)
            or draw(p, ticks[i]) != c
        ):
            raise ValueError("draft policy drift")
        menus[i] = ((deck, offers, act), p, c)
        if len(p) > 1:
            prev = draw(mix(raw), ticks[i])
            counts.update(
                menus=1,
                exposed=int(np.any(x)),
                changed=int(c != prev),
                skip_change=int(offers[c][0] != offers[prev][0]),
                exploration_change=int(c != draw(mix(z, 0), ticks[i])),
                low_mass=int(mix(z, 0)[c] < np.log(0.01)),
            )
    data = [[], [], []]
    index = {}
    for r in decode(path):
        i = r["index"]
        if not 0 <= i < len(ticks) or r["a"] != draw(r["logits"], ticks[i]):
            raise ValueError("sampler drift")
        counts.update(checked=1)
        k = 2 if r["is_combat"] else int(r["dtype"] != 10)
        if k == 0:
            menu, z, c = menus.pop(i)
            index[i] = menu
            if (
                r["a"] != c
                or not np.allclose(r["logits"], z, rtol=0, atol=1e-5)
                or not np.array_equal(r["cls_kind"], np.array(menu[1])[:, 0])
            ):
                raise ValueError("stale stored logits")
        if r["n_classes"] > 1:
            data[k].append(r)
    if menus:
        raise ValueError("unmatched reward")
    return data, index


def score(g, judge):
    game = {k: v for k, v in g.items() if k not in ("kg", "fork")}
    r = judge.evaluate(game)["reward"]
    if bool(r) != bool(g["won"]) or not 0 <= r <= 1:
        raise ValueError("payout")
    return [int(g["won"]), r]


def root(g, branches, judge, counts):
    if not branches:
        return None
    i, act, _, _, n = branches[0]["fork"]
    pay = np.asarray([score(b, judge) for b in branches]).reshape(2, n, 2)
    y = pay.mean(0)
    j = next(j for j, p in enumerate(g["picks"]) if p[-1] == i)
    _, _, _, _, x, z = g["kg"][j]
    rare = (np.exp(mix(z)) < 0.12) & (np.asarray(x)[:, 4] > 0)
    err = np.abs(pay[0] - pay[1])
    counts.update(
        roots=1,
        legal=n,
        branches=2 * n,
        supported_low=int(rare.any()),
        won_both=int(np.all(y[:, 0] == 1)),
        mixed_wins=int(np.ptp(y[:, 0]) > 0),
        mixed_reward=int(np.ptp(y[:, 1]) > 0),
        rep_win_flip=int(err[:, 0].sum()),
        joy_spread=float(np.ptp(y[:, 1])),
        low_outperforms=int(
            bool(rare.any()) and y[rare, 1].max() > y[np.argmax(z), 1] + 1e-6
        ),
    )
    counts["act" + str(act)] += 1
    return i, y


def load(net, wait=False, seeds=TRAIN):
    if json.loads((OUT / "lock.json").read_text()) != manifest():
        raise ValueError("plan")
    judge = Joy16RewardModel()
    logs = {h: Counter() for h in ROLES}
    pay, menus, pairs, items = {}, {}, {}, []
    for s in seeds:
        for h, hero in enumerate(ROLES):
            f = DATA / f"{hero}-{s}.gz"
            if wait:
                for _ in range(480):
                    if f.exists():
                        break
                    time.sleep(1)
            g, *branches = read(f)
            verify(g, branches)
            key = (h, s)
            counts = logs[hero]
            data, meta = views(g, hero, s, f.with_suffix(".bin"), counts)
            pay[key] = score(g, judge)
            counts.update(starts=1, wins=int(g["won"]))
            menus.update({(key, i): m for i, m in meta.items()})
            label = root(g, branches, judge, counts)
            if label:
                i, y = label
                pairs[key, i] = y
            for k, cap in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, k, 103])
                n = len(data[k])
                for i in rng.choice(n, min(cap or n, n), replace=False):
                    x = data[k][i]
                    items.append(
                        {
                            "raw": x,
                            "bias": np.zeros_like(x["logits"]),
                            "route": k,
                            "adv": 0.0,
                            "key": key,
                        }
                    )
                    counts[ROUTES[k]] += 1
        print("verified", s, len(pairs), flush=True)
    for u in items:
        u["weight"] = 0.5 / logs[ROLES[u["key"][0]]][ROUTES[u["route"]]]
    parts = batches(net, items)
    it = iter(sorted(items, key=lambda r: (r["route"], r["raw"]["n_tok"])))
    for j, b in enumerate(parts):
        rows = [next(it) for _ in b["action"]]
        b["ids"] = [(r["key"], r["raw"]["index"]) for r in rows]
        if any(
            r["raw"]["a"] != c or r["route"] != b["route"]
            for r, c in zip(rows, b["action"].tolist(), strict=True)
        ):
            raise ValueError("collation")
        if not b["route"]:
            parts[j] = attach(b, menus)
    if next(it, None) is not None:
        raise ValueError("lost rows")
    return parts, pay, pairs, logs


def targets(parts, pay, pairs, column):
    import torch

    rms = np.zeros((3, len(ROLES)))
    avg = [
        np.mean([v[column] for (r, _), v in pay.items() if r == h])
        for h in range(len(ROLES))
    ]
    n = len(pay) // len(ROLES)
    denom = 0.0
    used = set()
    for b in parts:
        pref = torch.zeros(len(b["ids"]), b["legal"].shape[1], b["legal"].shape[1])
        for i, idx in enumerate(b["ids"]):
            key, _ = idx
            h = key[0]
            v = (pay[key][column] - avg[h]) * n / (n - 1)
            b["adv"][i] = float(v)
            rms[b["route"], h] += 2.0 * float(b["weight"][i]) * v**2
            if idx not in pairs:
                continue
            used.add(idx)
            y = pairs[idx][:, column]
            if b["route"] or len(y) != int(b["legal"][i].sum()):
                raise ValueError("partial support")
            d = np.maximum(0, y[:, None] - y[None, :])
            denom += d.sum()
            pref[i, : len(y), : len(y)] = torch.as_tensor(d)
        b["pref"] = pref if pref.any() else None
    if used != pairs.keys() or denom <= 0:
        raise ValueError("unmatched ranking")
    for b in parts:
        for i, ((h, _), _) in enumerate(b["ids"]):
            b["adv"][i] /= max(1e-6, rms[b["route"], h] ** 0.5)
        if b["pref"] is not None:
            b["pref"] /= float(denom)
