"""Bind independent rollouts and action forks to their original draft tokens."""

import json
from collections import Counter

import numpy as np

from g7_fit import attach
from g8_data import root, score, views
from g10_edges import bind
from g14_collect import (
    DATA,
    EXTRA,
    OUT,
    ROLES,
    TRAIN,
    digest,
    protocol,
    read,
    select,
    split,
    verify,
)
from joyrm.joy16 import Joy16RewardModel
from kg_fit import ROUTES, batches


def load(net, seeds=TRAIN):
    if json.loads((OUT / "sampling.json").read_text()) != protocol():
        raise ValueError("sampling setup changed")
    records = json.loads((OUT / "inputs.json").read_text()) if seeds == TRAIN else None
    counts = {h: Counter() for h in ROLES}
    judge = Joy16RewardModel()
    pay, menus, raw, pairs = {}, {}, {}, {}
    items = []
    for s in seeds:
        for h, role in enumerate(ROLES):
            tag = f"{role}-{s}"
            f = DATA / (tag + ".gz")
            b = f.with_suffix(".bin")
            extra = EXTRA / f.name
            if records and records[tag] != [digest(i) for i in (f, b, extra)]:
                raise ValueError("training inputs changed")
            g, *branches = read(f)
            verify(g, branches)
            roots = select(g, branches[0]["fork"][0] if branches else -1)
            others = split(g, read(extra), roots)
            key = h, s
            log = counts[role]
            pay[key] = score(g, judge)
            log.update(starts=1, wins=int(g["won"]))
            for group in [branches, *others.values()]:
                if not group:
                    continue
                i, y = root(g, group, judge, log)
                if (key, i) in pairs:
                    raise ValueError("duplicate menu")
                pairs[key, i] = y
            rows, meta = views(g, role, s, b, log)
            menus.update({(key, i): m for i, m in meta.items()})
            for route, limit in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, route, 104])
                n = len(rows[route])
                for j in rng.choice(n, min(limit or n, n), replace=False):
                    r = rows[route][j]
                    if not route:
                        raw[key, r["index"]] = r
                    items.append(
                        {
                            "key": key,
                            "route": route,
                            "raw": r,
                            "adv": 0.0,
                            "bias": np.zeros_like(r["logits"]),
                        }
                    )
                    log[ROUTES[route]] += 1
    for r in items:
        r["weight"] = 0.5 / counts[ROLES[r["key"][0]]][ROUTES[r["route"]]]
    parts = batches(net, items)
    seq = iter(sorted(items, key=lambda r: (r["route"], r["raw"]["n_tok"])))
    for j, batch in enumerate(parts):
        batch["ids"] = []
        for a in batch["action"].tolist():
            r = next(seq)
            if r["route"] != batch["route"] or r["raw"]["a"] != a:
                raise ValueError("wrong learner order")
            batch["ids"].append((r["key"], r["raw"]["index"]))
        if not batch["route"]:
            parts[j] = attach(batch, menus)
    if next(seq, None) is not None:
        raise ValueError("missing learner rows")
    bind(net, parts, raw, menus)
    return parts, pay, pairs, counts
