"""Estimate changes from a single decision with the continuation held fixed."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g33_fixed import interval, prob
from g45_train import bias
from g46_diagnose import preference
from g46_train import paired
from g47_fixed import policies
from g48_check import gate, score
from g48_features import option
from g48_train import read, utility


def summarize(rows):
    grouped = defaultdict(list)
    for case, data in rows:
        grouped[case].append(data)
    result = {"menus": len(rows), "roots": len(grouped)}
    if rows:
        for k in rows[0][1]:
            result[k] = interval(
                [np.mean([d[k] for d in batch]) for batch in grouped.values()]
            )
    return result


def effects(rows):
    groups = defaultdict(list)
    for r in rows:
        z = np.asarray(r["logits"], float)
        ref = prob(z)
        v = np.asarray(r["returns"], float).mean(0)
        name = ("turn", "turn", "potion", "mixed", "map", "camp")[r["group"]]
        for mode in ("short", "long", "trust") if r["dtype"] == 1 else ("build",):
            p = prob(z + score(mode, option(r)))
            delta = p - ref
            q = utility(r, "long").mean(0)
            d = {
                "change": float(p.argmax() != z.argmax()),
                "tv": abs(delta).sum() / 2,
                "progress": delta @ q,
                "rule": delta @ v[:, 1],
                "cleared": delta @ v[:, 2],
                "acts": delta @ v[:, 3],
            }
            if r["dtype"] == 1:
                d.update(
                    now=delta @ utility(r, "short").mean(0),
                    survival=delta @ v[:, 4],
                    potion=delta @ np.isin(r["cls_kind"], [4, 5]),
                )
            for key in (name, "all", "late" if r["act"] > 1 else "early"):
                groups[mode + "_" + key].append((r["case"], d))
    return {k: summarize(rs) for k, rs in groups.items()}


def draft(rows, zs):
    out = defaultdict(list)
    for r, z in zip(rows, zs, strict=True):
        skip = r["cls_kind"] == 18
        take = r["cls_kind"] == 17
        if skip.sum() != 1 or not take.any():
            continue
        z = np.asarray(z, float)
        base = prob(z)
        p = prob(gate(r, z))
        np.testing.assert_allclose(
            base[take] / base[take].sum(), p[take] / p[take].sum(), atol=1e-10
        )
        screen = preference(r, "new")
        q = preference(r, "new", True).mean(0)
        a = {
            "before": base[skip].sum(),
            "after": p[skip].sum(),
            "diff": (p - base)[skip].sum(),
            "change": float(z.argmax() != p.argmax()),
            "progress": (p - base) @ q,
            "rule": (p - base) @ r["new"][4:, :, 1].mean(0),
        }
        item = (r["case"], a)
        out["optional"].append(item)
        if (
            np.all(screen[:, skip] > screen[:, take] + 1e-9)
            and q[skip][0] > q[take].max() + 1e-9
        ):
            out["confirmed_skip"].append(item)
        if (
            (screen[:, take] > screen[:, skip] + 1e-9).all(0)
            & (q[take] > q[skip][0] + 1e-9)
        ).any():
            out["confirmed_take"].append(item)
    return {k: summarize(rs) for k, rs in out.items()}


def graph(cards, by, h):
    out = defaultdict(list)
    for i, r in enumerate(cards):
        if r["hero"] != h:
            continue
        t = r["cls_kind"] == 17
        g = bias(r)[t]
        if not t.any() or np.ptp(g) <= 1e-6:
            continue
        q = preference(r, "new", True).mean(0)
        j = r["new"][4:, :, 1].mean(0)
        base = prob(gate(r, by["carryOff47"][i].astype(float)))
        for name, k in (("learned", "rank47"), ("heavy", "carryHeavy47")):
            p = prob(gate(r, by[k][i].astype(float)))
            u = p[t] / p[t].sum()
            b = base[t] / base[t].sum()
            out[name].append(
                (
                    r["case"],
                    {
                        "conditional_change": float(u.argmax() != b.argmax()),
                        "top_change": float(p.argmax() != base.argmax()),
                        "take": (p - base)[t].sum(),
                        "conditional_bias": (u - b) @ g,
                        "conditional_progress": (u - b) @ q[t],
                        "progress": (p - base) @ q,
                        "rule": (p - base) @ j,
                    },
                )
            )
    return {k: summarize(rs) for k, rs in out.items()}


def main():
    torch.set_num_threads(1)
    rows, info = read("panel")
    cards, panel = paired("panel")
    by = policies(cards, ["rank47", "carryHeavy47", "carryOff47"])
    zs = by["rank47"]
    report = {
        "source": info,
        "paired": panel,
        "decisions": {},
        "draft": {},
        "graph": {},
    }
    for h in HEROES:
        report["graph"][h] = graph(cards, by, h)
        report["decisions"][h] = effects([r for r in rows if r["hero"] == h])
        pairs = [(r, z) for r, z in zip(cards, zs, strict=True) if r["hero"] == h]
        report["draft"][h] = draft(*zip(*pairs, strict=True))
    Path("results/graph48-fixed.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
