"""Confirm rare actions out of sample. Use the same continuation policy for every choice."""

import json

import numpy as np
import torch

from g26_eval import HEROES
from g33_fixed import best, interval, prob
from g35_stage_audit import state
from g36_probe import split_gap
from g39_model import Context
from g40_eval import OUT, POLICIES, lock
from g40_fixed import readout
from g40_menus import lock as fixed_lock
from g40_report import save

KEYS = ("pre", "course", "flat", "fork", "late")


def probe(m):
    data = np.asarray(m["values"])[1:]
    if data.shape != (4, m["n"], 7):
        raise ValueError("missing held-out continuations")
    price = 0.5 * (data[:, :, 2] + data[:, :, 5])
    before = prob(np.array(m["logits"]))
    u, v = price[:2].mean(0), price[2:].mean(0)
    i = best(u)
    skip = [j for j, (kind, _) in enumerate(m["opts"]) if kind == 18]

    def inc(q, j):
        return float(q[j] - np.delete(q, j).mean())

    return {
        "rare": i if i is not None and before[i] < 0.001 else None,
        "rare_value": inc(v, i) if i is not None else None,
        "rare_repeat": i is not None and best(v) == i,
        "skip": skip[0] if skip else None,
        "pick_sign": inc(u, skip[0]) if skip else None,
        "confirm": inc(v, skip[0]) if skip else None,
        "score": price.mean(0),
        "opportunity": [inc(col, skip[0]) for col in data.mean(0).T] if skip else None,
    }


def report(menus, records):
    group = list(map(probe, menus))
    rare = [i for i, r in enumerate(group) if r["rare"] is not None]
    hit = [
        i
        for i, r in enumerate(group)
        if r["skip"] is not None and r["pick_sign"] * r["confirm"] > 1e-14
    ]
    good = np.array([group[i]["confirm"] > 0 for i in hit], dtype=bool)
    opportunities = [r["opportunity"] for r in group if r["skip"] is not None]
    report = {
        "menus": len(group),
        "with_skip": len(opportunities),
        "skip_minus_average": {
            k: interval([x[i] for x in opportunities])
            for i, k in ((2, "joy"), (3, "act1"), (6, "floor"))
        },
        "rare": len(rare),
        "rare_repeat": sum(int(group[i]["rare_repeat"]) for i in rare),
        "rare_vs_others": interval([group[i]["rare_value"] for i in rare]),
        "stable_skip_better": int(good.sum()),
        "stable_skip_worse": int((~good).sum()),
        "actors": {},
        "paired": {},
    }
    for k, d in records.items():
        p = np.array([d[i][1]["skip"] for i in hit])
        report["actors"][k] = {
            "rare_mass": interval([d[i][1]["p"][group[i]["rare"]] for i in rare]),
            "skip_prob_better": interval(p[good]),
            "skip_prob_worse": interval(p[~good]),
            "skip_gap": split_gap(p, good),
        }
    for k, q in (
        ("fork", "flat"),
        ("fork", "pre"),
        ("late", "fork"),
        ("course", "pre"),
    ):
        report["paired"][k + "-" + q] = interval(
            [
                float((a[1]["p"] - b[1]["p"]) @ r["score"])
                for a, b, r in zip(records[k], records[q], group, strict=True)
            ]
        )
    return report


def main():
    torch.set_num_threads(1)
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in fixed_lock().items()):
        raise ValueError("panel changed")
    result = {"actors": {k: lock(k)["model"] for k in KEYS}}
    for h in HEROES:
        runs = {}
        for k in KEYS:
            model = Context(False)
            model.load_state_dict(state(POLICIES[k]))
            runs[k] = readout(model.eval(), panel[h], k == "pre")
        result[h] = report(panel[h], runs)
        print(h, result[h]["rare"], result[h]["rare_repeat"])
    save("-transfer", result)


if __name__ == "__main__":
    main()
