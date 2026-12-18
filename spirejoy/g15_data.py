"""Keep simulated labels disjoint from all human and evaluation data."""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from g7_fit import attach
from g8_data import views
from g10_edges import bind
from g15_collect import (
    DATA,
    OUT,
    REPS,
    ROLES,
    TRAIN,
    digest,
    groups,
    plan,
    read,
    select,
    write,
)
from g15_model import mapped
from joy17_rewards import check
from joyrm.joy17 import Joy17RewardModel
from kg_fit import ROUTES, batches

LABELS = OUT / "labels"


def payment(g, judge):
    clean = {k: v for k, v in g.items() if k not in ("kg", "fork")}
    r = judge.evaluate(clean)
    if (
        r["version"] != "JoyRM/17"
        or not 0 <= r["reward"] <= 1
        or bool(r["reward"]) != g["won"]
    ):
        raise ValueError("wrong terminal score")
    return [int(g["won"]), r.get("rule16", {}).get("reward", 0.0), r["reward"]]


def score(wait=False):
    LABELS.mkdir(parents=True, exist_ok=True)
    judge = Joy17RewardModel()
    spec = {"rm": check(), "code": digest(Path(__file__))}
    write(LABELS / "spec.json", spec)
    photos = {}
    for s in TRAIN:
        for h in ROLES:
            tag = f"{h}-{s}"
            f = DATA / (tag + ".gz")
            if wait:
                for _ in range(3600):
                    if f.exists():
                        break
                    time.sleep(1)
            dest = LABELS / (tag + ".json")
            if not dest.exists():
                g, *lines = read(f)
                roots = groups(g, lines, select(g, h, s))
                payments = {}
                for i, group in roots.items():
                    values = np.asarray([payment(b, judge) for b in group]).reshape(
                        REPS, -1, 3
                    )
                    payments[i] = values.tolist()
                write(
                    dest, {"g": digest(f), "pay": payment(g, judge), "roots": payments}
                )
            if json.loads(dest.read_text())["g"] != digest(f):
                raise ValueError("mismatched simulation")
            photos[tag] = digest(dest)
        print(s, len(photos), flush=True)
    write(LABELS / "records.json", photos)


def load(net, seeds=TRAIN):
    full = seeds == TRAIN
    if full and json.loads((OUT / "sampling.json").read_text()) != plan():
        raise ValueError("sampling setup changed")
    if json.loads((LABELS / "spec.json").read_text()) != {
        "rm": check(),
        "code": digest(Path(__file__)),
    }:
        raise ValueError("stale scoring code")
    if full:
        records = json.loads((OUT / "inputs.json").read_text())
        labels = json.loads((LABELS / "records.json").read_text())
    counts = {h: Counter() for h in ROLES}
    pay, menus, raw, pairs = {}, {}, {}, {}
    items = []
    for s in seeds:
        for h, role in enumerate(ROLES):
            tag = f"{role}-{s}"
            f = DATA / (tag + ".gz")
            b = f.with_suffix(".bin")
            y = LABELS / (tag + ".json")
            if full and (
                records[tag] != [digest(f), digest(b)] or digest(y) != labels[tag]
            ):
                raise ValueError("training inputs changed")
            r = json.loads(y.read_text())
            if r["g"] != digest(f):
                raise ValueError("different rollout")
            g, *lines = read(f)
            roots = groups(g, lines, select(g, role, s))
            key = h, s
            log = counts[role]
            pay[key] = r["pay"]
            log.update(starts=1, wins=int(g["won"]))
            for i, group in roots.items():
                values = np.array(r["roots"][str(i)])
                if values.shape != (REPS, len(group) // REPS, 3):
                    raise ValueError("missing payoff")
                pairs[key, i] = values.mean(0)
                log.update(
                    roots=1,
                    legal=values.shape[1],
                    branches=len(group),
                    variable=int(np.ptp(values[:, :, 0], axis=0).sum()),
                )
            rows, meta = views(g, role, s, b, log)
            menus.update({(key, i): m for i, m in meta.items()})
            for route, limit in enumerate((None, 12, 24)):
                rng = np.random.default_rng([h, s, route, 105])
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
            parts[j] = mapped(attach(batch, menus), menus)
    if next(seq, None) is not None:
        raise ValueError("missing learner rows")
    bind(net, parts, raw, menus)
    return parts, pay, pairs, counts


if __name__ == "__main__":
    score(wait=True)
