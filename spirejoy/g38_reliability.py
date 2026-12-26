"""Does the direction of a three-stream comparison survive a fourth stream?"""

import json
from itertools import combinations

import numpy as np

from g26_eval import HEROES
from g27_graph import COEFS
from g38_design import OUT
from g38_menus import lock
from g38_pairs import comparisons
from g38_report import save


def check(menu):
    values = np.asarray(menu["values"])[1:]
    if values.shape != (4, menu["n"], 7) or not np.isfinite(values).all():
        raise ValueError("missing continuations")
    rewards = (values[:, :, 2] + values[:, :, 5]) / 2
    records = []
    for i, j, gap in comparisons(rewards[:3]):
        delta = rewards[3, i] - rewards[3, j]
        records.append(
            [
                gap,
                delta,
                delta > 1e-9,
                delta < -1e-9,
                values[3, i, 6] - values[3, j, 6],
                values[3, i, 3] - values[3, j, 3],
            ]
        )
    return np.array(records, dtype=float).reshape(-1, 6)


def summarize(menus):
    rows = [check(m) for m in menus]
    means = [v.mean(axis=0) for v in rows if len(v)]
    scored = np.array(means)
    if not len(scored):
        raise ValueError("empty stability test")
    rng = np.random.default_rng(3804)
    dist = scored[rng.integers(0, len(scored), (5000, len(scored)))].mean(1)
    estimate = np.vstack([scored.mean(0), np.quantile(dist, [0.025, 0.975], axis=0)]).T
    columns = (
        "selection_margin",
        "heldout_margin",
        "same_direction",
        "opposite_direction",
        "floor_diff",
        "act1_diff",
    )
    return {
        "menus": len(menus),
        "informative": len(scored),
        "comparisons": sum(map(len, rows)),
        "possible": sum(1 for m in menus for _ in combinations(range(m["n"]), 2)),
        **dict(zip(columns, estimate.tolist(), strict=True)),
    }


def graph_contrast(menus):
    """Compare high and low graph advice within one reward, excluding skip."""
    rows = []
    eligible = 0
    for m in menus:
        cards = np.array([a == 17 for a, _ in m["opts"]])
        if cards.sum() < 2:
            continue
        eligible += 1
        edge = (np.array(m["edge"]) @ COEFS["strong"])[cards]
        if np.ptp(edge) < 1e-7:
            continue
        values = np.array(m["values"])[1:, cards]
        reward = (values[:, :, 2] + values[:, :, 5]).mean(0) / 2
        high = np.isclose(edge, edge.max())
        low = np.isclose(edge, edge.min())
        if (high & low).any():
            raise ValueError("ambiguous graph tie")
        raw = np.array(m["logits"])[cards] - edge
        rows.append(
            [
                reward[high].mean() - reward[low].mean(),
                float(high[raw.argmax()]),
                float(high[(raw + edge).argmax()]),
                float(high[(raw + 4 * edge).argmax()]),
            ]
        )
    if not rows:
        return {"eligible": eligible, "distinct": 0}
    deltas = np.array(rows)
    n = len(rows)
    boot = deltas[np.random.default_rng(3807).integers(0, n, (5000, n)), 0].mean(1)
    return {
        "eligible": eligible,
        "distinct": n,
        "mean_gap": [
            float(deltas[:, 0].mean()),
            *np.quantile(boot, [0.025, 0.975]).tolist(),
        ],
        "better": int((deltas[:, 0] > 1e-9).sum()),
        "worse": int((deltas[:, 0] < -1e-9).sum()),
        "top_overlaps": deltas[:, 1:].sum(0).astype(int).tolist(),
    }


if __name__ == "__main__":
    panel = json.loads((OUT / "panel.json").read_text())
    if any(panel[k] != v for k, v in lock().items()):
        raise ValueError("mixed panels")
    save(
        "-reliability",
        {h: {**summarize(panel[h]), "cards": graph_contrast(panel[h])} for h in HEROES},
    )
