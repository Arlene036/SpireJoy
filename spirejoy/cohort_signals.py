"""How often can one scoring term even change what the training target prefers?"""

from collections import Counter, defaultdict

import numpy as np

from chord_loss import preferences
from cohort_fit import siblings
from cohort_rewards import ROOT, load
from joyrm.cohort import CohortRewardModel
from joyrm.ember import components
from junction_data import write
from rise_signal import contrast
from v9_collect import ROLES
from wake_rewards import inputs

AXES = ("realized", "combat", "conversion", "scaling", "recurrence", "off_axis")


def rescored(r):
    if not r["reward"]:
        return [0.0] * (1 + len(AXES))
    values = [r[k] for k in AXES]

    def reward(x):
        j = components(*x)[0]
        return 0.1 + 0.9 * j * j

    if reward(values) != r["reward"]:
        raise ValueError("different score")
    return [r["reward"]] + [
        reward([0 if i == j else value for j, value in enumerate(values)])
        for i in range(len(values))
    ]


def summarize(y, without, has_suffix):
    counts = contrast(without, y)
    # A strict reversal on the mean payoff and on the smoothed comparison
    # are different tests. Keep both; the deployed actor may choose neither.
    before = np.flatnonzero(
        np.isclose(without.mean(0), without.mean(0).max(), atol=1e-8, rtol=0)
    )
    after = np.flatnonzero(np.isclose(y.mean(0), y.mean(0).max(), atol=1e-8, rtol=0))
    counts["disjoint_best"] = int(not set(before) & set(after))
    counts["absolute_pair_change"] = float(
        np.abs(preferences(y) - preferences(without))[np.triu_indices(4, k=1)].sum()
    )
    if has_suffix:

        def residual(x):
            return siblings(np.stack((x > 0, x), axis=2))[:, :, 1]

        a, b = residual(without), residual(y)
        counts.update(
            suffixes=int(a.size),
            changed=int((np.abs(a - b) > 1e-8).sum()),
            sign_flips=int((a * b < -1e-12).sum()),
        )
    return counts


def main():
    model = CohortRewardModel()
    table = load()
    groups = defaultdict(list)
    for split, key, i, _, g in inputs():
        if split == "natural":
            continue
        r = model.evaluate(g)
        if r["reward"] != table[split][key][i] or i != len(groups[split, key]):
            raise ValueError("out of sequence")
        groups[split, key].append(rescored(r))
    metrics = {h: defaultdict(Counter) for h in ROLES}
    for (split, key), rows in groups.items():
        m = metrics[key.split("-")[0]]
        v = np.asarray(rows).reshape(-1, 4, 1 + len(AXES))
        for i, k in enumerate(AXES, 1):
            m[k].update(
                summarize(v[:, :, 0], v[:, :, i], split in ("expanded", "density"))
            )
    for h, m in metrics.items():
        for k, c in m.items():
            print(
                h,
                k,
                c["menus"],
                c["label_flips"],
                c["disjoint_best"],
                c["suffixes"],
                c["sign_flips"],
            )
            if c["menus"] != 80 or c["suffixes"] != 528:
                raise ValueError("wrong population")
    write(ROOT / "signals.json", metrics)


if __name__ == "__main__":
    main()
