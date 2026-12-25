"""Would a different first pick help with a common frozen continuation?

All labels are from the disjoint base holdout and every legal option has equal
replication. Permute only mapped candidate positions, leaving skips, unrecognized
cards, offer order, network weights and the scoring rule fixed.
"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g15_probe import choices, inputs
from g21_collect import OUT, ROLES, digest, write
from g21_data import validate
from g21_panels import held
from g21_run import ACTORS, relation

PAIRS = (
    ("guide", "win"),
    ("guide", "soft"),
    ("guide", "off"),
    ("guide", "shift"),
    ("heavy", "guide"),
    ("heavy", "off"),
    ("win", "win_off"),
    ("off", "win_off"),
    ("guide", "reverse"),
)


def shift(pair, step):
    if step not in (-1, 1):
        raise ValueError("non-unit shift")
    out = []
    for b in pair[0]:
        alt = dict(b)
        for k in ("graph", "adjacent", "neighbors"):
            alt[k] = b[k].clone()
        for j, valid in enumerate(b["legal"] & b["mapped"]):
            idx = valid.nonzero().flatten()
            if len(idx) < 2:
                continue
            other = idx.roll(step)
            alt["graph"][j, idx] = b["graph"][j, other]
            for k in ("adjacent", "neighbors"):
                alt[k][j, :, idx] = b[k][j, :, other]
        out.append(alt)
    return out, pair[1]


def summarize(rows):
    if not rows:
        return {"seeds": 0, "menus": 0}
    x = np.stack([np.mean(v, axis=0) for v in rows.values()])
    indices = np.random.default_rng(21044).integers(len(x), size=(5000, len(x)))
    return {
        "seeds": len(rows),
        "menus": sum(map(len, rows.values())),
        "mean": x.mean(0).tolist(),
        "ci95": np.quantile(x[indices].mean(1), [0.025, 0.975], axis=0).tolist()
        if len(x) > 1
        else None,
    }


def compare(groups, menus, stats, rank, h):
    result = {}
    for a, b in PAIRS:
        data = defaultdict(list)
        changed = defaultdict(list)
        stats_count = Counter()
        for i, (hero, s) in enumerate(groups):
            if hero != h:
                continue
            y = stats[i][2].mean(0)
            if len(y) != len(menus[i][1]):
                raise ValueError("action support")
            u, v = rank[a][i], rank[b][i]
            diff = u - v
            value = diff @ y
            data[s].append(value)
            if not np.any(diff):
                continue
            changed[s].append(value)
            stats_count["changed"] += 1
            stats_count["rule_better"] += int(value[1] > 1e-7)
            stats_count["rule_worse"] += int(value[1] < -1e-7)
            stats_count["same_win_rate"] += int(abs(value[0]) < 1e-7)
        result[a + "-" + b] = {
            "total": summarize(data),
            "conditional": summarize(changed),
            "counts": dict(stats_count),
        }
    return result


def main():
    import torch

    torch.set_num_threads(1)
    validate("base")
    meta, menus, groups, stats = held()
    pair = inputs(meta, menus)
    z = {}
    for k in ("guide", "win", "soft"):
        cfg = relation(k)

        def evaluate(p, config, mode="full", k=k):
            return choices(p, k, [mode], relation=config, actors=ACTORS)[mode]

        off = {**cfg, "scale": 0.0, "gain": 0.0, "lambda": 0.0}
        z[k] = evaluate(pair, cfg)
        z[k + "_off"] = evaluate(pair, off)
        if k == "guide":
            z["reverse"] = evaluate(pair, cfg, "reverse")
            z["heavy"] = evaluate(pair, {**cfg, "lambda": 7.0})
            z["right"] = evaluate(shift(pair, 1), cfg)
            z["left"] = evaluate(shift(pair, -1), cfg)
    z["off"] = z.pop("guide_off")
    rank = {
        k: [np.eye(len(row))[row.argmax()] for row in vals] for k, vals in z.items()
    }
    rank["shift"] = [
        (a + b) / 2 for a, b in zip(rank["left"], rank["right"], strict=True)
    ]
    for i, (_, opts, _) in enumerate(menus):
        if not np.allclose(z["soft_off"][i], stats[i][0], atol=0.0005, rtol=0):
            raise ValueError("different parent scores")
        for k, off in (
            ("guide", "off"),
            ("win", "win_off"),
            ("heavy", "off"),
            ("right", "off"),
            ("left", "off"),
            ("reverse", "off"),
        ):
            if (opts[rank[k][i].argmax()][0] == 18) != (
                opts[rank[off][i].argmax()][0] == 18
            ):
                raise ValueError("skip interference")
    report = {
        "source": digest(OUT / "base" / "labels.json"),
        "columns": ["W", "R"],
        "policies": {k: ACTORS[k] for k in ("guide", "win", "soft")},
        "heavy": 7.0,
        "lambda": relation("guide")["lambda"],
    }
    for h in ROLES:
        report[h] = compare(groups, menus, stats, rank, h)
        for k, v in report[h].items():
            print(
                h,
                k,
                v["conditional"]["menus"],
                np.round(v["total"]["mean"], 4).tolist(),
                flush=True,
            )
    write(Path("results/graph21-matched.json"), report)


if __name__ == "__main__":
    main()
