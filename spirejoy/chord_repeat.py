"""How often does extra replication repair the *same* held comparison?"""

from collections import Counter

import numpy as np

from chord_extend import more
from junction_data import load
from v9_collect import ROLES


def direction(x):
    a = np.asarray(x, float)
    i, j = np.triu_indices(a.shape[1], 1)
    diffs = a[:, i, 1] - a[:, j, 1]
    return diffs * a[:, i, 0] * a[:, j, 0]


def paired(first, augmented, checks):
    d = direction(checks)
    a = d * direction(first).sum(0)
    b = d * direction(augmented).sum(0)
    both = (a != 0) & (b != 0)
    return Counter(
        comparable=int(both.sum()),
        before=int(((a > 0) & both).sum()),
        after=int(((b > 0) & both).sum()),
        gained=int(((a < 0) & (b > 0)).sum()),
        lost=int(((a > 0) & (b < 0)).sum()),
        new=int(((a == 0) & (b != 0)).sum()),
        new_correct=int(((a == 0) & (b > 0)).sum()),
        removed=int(((a != 0) & (b == 0)).sum()),
        removed_correct=int(((a > 0) & (b == 0)).sum()),
    )


def compare(streams):
    data = load()
    extra, check = more(data), more(data, held=True)
    counts = {h: Counter() for h in ROLES}
    for m in data:
        k = m["key"]
        if k in extra:
            r = m["outcomes"]
            part = paired(r, r + extra[k], check[k])
            counts[k.split("-")[0]].update(part)
    c = Counter()
    for result in counts.values():
        c.update(result)
    for name, subset in (("before", "removed"), ("after", "new")):
        if (
            c["comparable"] + c[subset] != streams[name]["pairs"]
            or c[name] + c[subset + "_correct"] != streams[name]["correct"]
        ):
            raise ValueError("wrong held cohort")
    return {**counts, "both": c}
