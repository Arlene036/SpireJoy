"""Hold every trajectory fixed and remove each term in turn. Diagnostic only."""

from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean

import numpy as np

from chord_loss import preferences
from joyrm.rise import RiseRewardModel
from junction_data import write
from rise_capture import ROOT
from rise_rewards import inputs, load
from v9_collect import ROLES

OUTPUT = ROOT / "signal.json"


def contrast(before, after):
    a, b = map(np.asarray, (before, after))
    if a.shape != b.shape or a.shape[1] != 4 or not np.array_equal(a > 0, b > 0):
        raise ValueError("mismatched alternative rollouts")
    p, q = preferences(a), preferences(b)
    vals = Counter(menus=1, streams=len(a))
    vals["unique_preference_changed"] = int((np.abs(p - q) > 1e-8).any())
    for i, j in combinations(range(4), 2):
        vals["label_flips"] += int((p[i, j] - 0.5) * (q[i, j] - 0.5) < -1e-12)
        vals["label_comparisons"] += 1
        ok = (a[:, i] > 0) & (a[:, j] > 0)
        x, y = a[ok], b[ok]
        left = x[:, i] - x[:, j]
        right = y[:, i] - y[:, j]
        vals["both_won"] += len(x)
        vals["win_order_flips"] += int((left * right < -1e-12).sum())
        vals["win_ties_broken"] += int(
            ((abs(left) < 1e-10) & (abs(right) > 1e-8)).sum()
        )
    return vals


def main():
    judge = RiseRewardModel()
    table = load()
    outcomes = defaultdict(list)
    scores = defaultdict(list)
    for idx, (split, key, i, g, old) in enumerate(inputs()):
        if idx % 256 == 0:
            print(idx, flush=True)
        role = key.split("-")[0]
        r = judge.evaluate(g)
        if r["reward"] != table[split][key][i]:
            raise ValueError("in-process score differs from external model")
        bonus = cost = 0.0
        if g["won"]:
            bonus = r["growth_bonus"]
            cost = r["gap_cost"]
            scores[role].append([r["scaling"], bonus, cost, r["realized"], r["joy"]])
        if split != "natural":
            new = r["reward"]
            outcomes[key].append([old, new - 0.9 * bonus, new + 0.9 * cost, new])
    result = {}
    for role in ROLES:
        total = defaultdict(Counter)
        for key, values in outcomes.items():
            if not key.startswith(role + "-"):
                continue
            x = np.array(values).reshape(-1, 4, 4)
            for col, label in enumerate(("both", "growth", "isolation")):
                total[label].update(contrast(x[:, :, col], x[:, :, 3]))
        s, b, c, p, j = np.array(scores[role]).T
        result[role] = {
            "ablation": total,
            "wins": len(s),
            "avg_S": mean(s),
            "avg_bonus": mean(b),
            "avg_cost": mean(c),
            "both_caps": int((s == 1).sum()),
            "capped_uncredited": int(((s == 1) & (p == 0)).sum()),
            "capped_below_threshold": int(((s == 1) & (j < 0.7)).sum()),
        }
        if total["both"]["menus"] != 72:
            raise ValueError("split drift")
    write(OUTPUT, result)
    print(result)


if __name__ == "__main__":
    main()
