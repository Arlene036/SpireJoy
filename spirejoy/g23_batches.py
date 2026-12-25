"""Crossed on-policy updates and a matched four-continuation control."""

import json
from collections import Counter, defaultdict

import numpy as np

from g8_data import targets, views
from g17_data import route, split_rows
from g17_fit import signed_payoff
from g21_batches import pack
from g21_collect import OUT as PREV
from g21_collect import ROLES, TRAIN, digest, read
from g22_batches import reservoir
from g22_data import SAMPLES
from g22_data import validate as original
from g22_reward import calibrate, scores
from g23_data import validate, voluntary
from g23_sample import HYBRIDS, OUT
from v9_data import decode

COLUMNS = {"guide": 2, "win": 0, "joint": 2}


def blocks(a, b):
    """Keep the two independent stream indices separate for reliability weighting."""
    x, y = np.asarray(a), np.asarray(b)
    if (
        x.ndim != 3
        or x.shape[0] != 2
        or y.shape != x.shape
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError("two matched panels required")
    return (x + y) / 2


def allowed(k, rows, seed):
    for row in reservoir(rows, seed):
        if k == "joint" or voluntary(k, row):
            yield row


def dataset(name, small):
    if name not in COLUMNS:
        raise ValueError(name)
    original()
    labels = json.loads((PREV / "start/labels.json").read_text())
    if name == "joint":
        full = json.loads((SAMPLES / "train.json").read_text())
        return labels, {("joint", t): v for t, v in full.items()}, {}
    if small:
        from g23_data import BASE, ROOT, Joy17RewardModel, label

        cfg = json.loads((ROOT / BASE / "relation.json").read_text())
        judge = Joy17RewardModel()
        y, locks = {}, {}
        for s in small:
            for hero in ROLES:
                t = f"{hero}-{s}"
                g = read(PREV / "start" / (t + ".gz"))[0]
                for k in HYBRIDS:
                    _, locks[k + "/" + t], y[k, t] = label(k, hero, s, g, judge, cfg)
        return labels, y, locks
    validate()
    returns = json.loads((OUT / "returns.json").read_text())
    locks = json.loads((OUT / "inputs.json").read_text())
    return labels, {tuple(key.split("/")): v for key, v in returns.items()}, locks


def data(net, name, small=None):
    ref = calibrate()
    labels, y, locks = dataset(name, small)
    modes = ("joint",) if name == "joint" else HYBRIDS
    col = COLUMNS[name]
    items = [[], []]
    menus, pay, roots = {}, {}, {}
    count = Counter()
    second = defaultdict(list)
    for s in small or TRAIN:
        for h, hero in enumerate(ROLES):
            t = f"{hero}-{s}"
            key = h, s
            src = PREV / "start" / (t + ".gz")
            label = labels[t]
            if [
                digest(src.with_suffix(ext)) for ext in (".gz", ".bin", ".tail")
            ] != label["files"]:
                raise ValueError("stale parent")
            g, *originals = read(src)
            rows, m = views(g, hero, s, src.with_suffix(".bin"), Counter())
            menus.update({(key, i): v for i, v in m.items()})
            pay[key] = scores(label["natural"], ref[hero])

            def add(x, stage, v, key=key, h=h):
                r = route(x)
                count[stage, h, r] += 1
                items[stage].append(
                    {
                        "key": key,
                        "route": r,
                        "adv": float(v),
                        "raw": x,
                        "bias": np.zeros_like(x["logits"]),
                    }
                )
                if stage:
                    second[h, r].append(v)

            for j, cap in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, j, 121])
                n = len(rows[j])
                for i in rng.choice(n, min(n, cap or n), replace=False):
                    add(rows[j][i], 0, 0)
            curves = {}
            for i, values in label["roots"].items():
                if name == "joint":
                    if y[name, t][i][:2] != values:
                        raise ValueError("joint prefix mismatch")
                    v = scores(y[name, t][i][:4], ref[hero])
                    curves[name, int(i)] = v[:2]
                    paired = blocks(v[:2], v[2:])
                else:
                    for k in modes:
                        curves[k, int(i)] = scores(y[k, t][i], ref[hero])
                    paired = blocks(*(curves[k, int(i)] for k in modes))
                if paired.shape != np.shape(values):
                    raise ValueError("mismatched legal set")
                roots[key, int(i)] = paired
            for k in modes:
                path = src if k == "joint" else OUT / k / src.name
                if k != "joint":
                    if [digest(path), digest(path.with_suffix(".tail"))] != locks[
                        k + "/" + t
                    ]:
                        raise ValueError("stale hybrid")
                    natural, *lines = read(path)
                    if natural != g:
                        raise ValueError("mismatched prefixes")
                else:
                    lines = originals
                seen = set()
                for b, samples in split_rows(lines, decode(path.with_suffix(".tail"))):
                    i, _, r, a, _ = b["fork"]
                    if (i, r, a) in seen:
                        raise ValueError("duplicate suffix")
                    seen.add((i, r, a))
                    v = signed_payoff(curves[k, i], r, a)[col]
                    choices = {
                        j: (q[1], opts, act)
                        for (act, _, opts, _, j), q in zip(
                            b["picks"], b["kg"], strict=True
                        )
                    }
                    for x in allowed(k, samples, [23, h, s, i, r, a]):
                        j = x["index"]
                        if not b["start"] <= j < b["end"]:
                            raise ValueError("forced action leaked into PPO")
                        if not route(x):
                            # Only one mode per arm can supply voluntary draft rows.
                            if (key, j) in menus:
                                raise ValueError("index collision")
                            menus[key, j] = choices[j]
                        add(x, 1, v)
                if len(seen) != sum(2 * len(v[0]) for v in label["roots"].values()):
                    raise ValueError("missing suffix")
    rms = {k: float(np.mean(np.square(v)) ** 0.5) for k, v in second.items()}
    for stage, group in enumerate(items):
        for it in group:
            h, r = it["key"][0], it["route"]
            it["weight"] = 0.5 / count[stage, h, r]
            if stage:
                it["adv"] /= max(1e-6, rms[h, r])
    natural, suffix = [pack(net, part, menus) for part in items]
    targets(natural, pay, {k: v.mean(0) for k, v in roots.items()}, col)
    for part in (natural, suffix):
        for b in part:
            b["weight"] *= 0.5
        for r in range(3):
            if (
                abs(
                    sum(float(b["weight"].sum()) for b in part if b["route"] == r) - 0.5
                )
                > 1e-5
            ):
                raise ValueError("unbalanced tower")
    stats = {
        hero: {
            title: [count[j, h, r] for r in range(3)]
            for j, title in enumerate(("natural", "suffix"))
        }
        for h, hero in enumerate(ROLES)
    }
    return natural, suffix, roots, stats
