"""Equal tower mass for natural and post-fork PPO. Never train on the forced pick."""

import json
from collections import Counter, defaultdict

import numpy as np

from g7_fit import attach
from g8_data import targets, views
from g10_edges import bind
from g15_model import mapped
from g17_data import route, split_rows
from g17_fit import signed_payoff
from g21_collect import ARMS, OUT, ROLES, digest, read
from g21_data import validate
from kg_fit import batches
from v9_data import decode


def pack(net, items, menus):
    raw = {(r["key"], r["raw"]["index"]): r["raw"] for r in items if not r["route"]}
    order = iter(sorted(items, key=lambda r: (r["route"], r["raw"]["n_tok"])))
    parts = batches(net, items)
    for k, b in enumerate(parts):
        b["ids"] = []
        for a in b["action"].tolist():
            item = next(order)
            x = item["raw"]
            if a != x["a"] or item["route"] != b["route"]:
                raise ValueError("shuffled actions")
            b["ids"].append((item["key"], x["index"]))
        if not b["route"]:
            parts[k] = mapped(attach(b, menus), menus)
    if next(order, None) is not None:
        raise ValueError("dropped actions")
    bind(net, parts, raw, menus)
    return parts


def data(net, k, col, *, check=True, subset=None):
    if k not in ("start", "fresh", "winfresh"):
        raise ValueError("reserved panel")
    folder = OUT / k
    if check:
        validate(k)
        labels = json.loads((folder / "labels.json").read_text())
        seeds = ARMS[k][2]
    else:
        if not subset:
            raise ValueError("empty smoke check")
        labels, seeds = subset
    items = [[], []]
    count = Counter()
    menus, pay, pairs, streams = {}, {}, {}, {}
    second = defaultdict(list)
    for s in seeds:
        for h, hero in enumerate(ROLES):
            key = h, s
            tag = f"{hero}-{s}"
            label = labels[tag]
            src = folder / (tag + ".gz")
            if [
                digest(src.with_suffix(ext)) for ext in (".gz", ".bin", ".tail")
            ] != label["files"]:
                raise ValueError("training sample changed")
            pay[key] = label["natural"]
            for i, ys in label["roots"].items():
                values = np.asarray(ys)
                if values.ndim != 3 or values.shape[0] != 2 or values.shape[2] != 3:
                    raise ValueError("incomplete pair")
                pairs[key, int(i)] = values.mean(0)
                streams[key, int(i)] = values
            g, *lines = read(src)
            rows, m = views(g, hero, s, src.with_suffix(".bin"), Counter())
            menus.update({(key, i): v for i, v in m.items()})

            def append_entry(x, stage, adv, h=h, key=key):
                if x["n_classes"] < 2:
                    return
                r = route(x)
                count[stage, h, r] += 1
                items[stage].append(
                    {
                        "key": key,
                        "route": r,
                        "adv": adv,
                        "raw": x,
                        "bias": np.zeros_like(x["logits"]),
                    }
                )
                if stage:
                    second[h, r].append(adv)

            for r, cap in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, r, 121])
                n = len(rows[r])
                for i in rng.choice(n, min(n, cap or n), replace=False):
                    append_entry(rows[r][i], 0, 0.0)
            for b, samples in split_rows(lines, decode(src.with_suffix(".tail"))):
                i, _, rep, a, _ = b["fork"]
                val = float(signed_payoff(streams[key, i], rep, a)[col])
                choices = {
                    idx: (q[1], opts, act)
                    for (act, _, opts, _, idx), q in zip(
                        b["picks"], b["kg"], strict=True
                    )
                }
                for x in samples:
                    if not route(x):
                        j = x["index"]
                        if (key, j) in menus:
                            raise ValueError("index collision")
                        menus[key, j] = choices[j]
                    append_entry(x, 1, val)
    rms = {k: float(np.mean(np.square(v)) ** 0.5) for k, v in second.items()}
    for stage, part in enumerate(items):
        for it in part:
            h, r = it["key"][0], it["route"]
            it["weight"] = 0.5 / count[stage, h, r]
            if stage:
                it["adv"] /= max(1e-6, rms[h, r])
    natural, suffix = [pack(net, part, menus) for part in items]
    targets(natural, pay, pairs, col)
    for b in [*natural, *suffix]:
        b["weight"] *= 0.5
    for r in range(3):
        for part in [natural, suffix]:
            if (
                abs(
                    sum(float(b["weight"].sum()) for b in part if b["route"] == r) - 0.5
                )
                > 1e-5
            ):
                raise ValueError("incomplete tower")
    stat = {
        h: {
            name: [count[stage, j, r] for r in range(3)]
            for stage, name in enumerate(("natural", "suffix"))
        }
        for j, h in enumerate(ROLES)
    }
    return natural, suffix, streams, stat
