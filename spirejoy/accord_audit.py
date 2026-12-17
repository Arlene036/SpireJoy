"""Report-only checks. Held continuation streams never enter fit()."""

import json
from collections import Counter
from itertools import combinations

import numpy as np

from accord_fit import score, training, validated
from accord_trial import ROOT
from cascade_reward import Cascade
from switch_collect import ROOT as SWITCH
from switch_collect import audit_prefix
from v9_collect import ROLES, read


def contrast(y, c):
    for a, b in combinations(range(y.shape[1]), 2):
        x = y[:, a, c] - y[:, b, c]
        if c:
            x = x * y[:, a, 0] * y[:, b, 0]
        yield float(x.mean())


def audit_pair(old, pooled, held, channel):
    if len(pooled) != 2 * len(old) or not np.array_equal(old, pooled[: len(old)]):
        raise ValueError("missing paired actor")
    alternate = pooled[len(old) :]
    pairs = Counter()
    a, b, p = [list(contrast(x, channel)) for x in (old, alternate, pooled)]
    for x, y, z in zip(a, b, p, strict=True):
        pairs["total"] += 1
        if x and y:
            pairs["comparable"] += 1
            pairs["opposed"] += int(x * y < 0)
        pairs["reversed"] += int(x * z < 0)
        pairs["new"] += int(not x and bool(z))
        pairs["erased"] += int(bool(x) and not z)
    if held is not None:
        # Evaluate both scores on exactly the same pairs. Tied predictions
        # earn half credit. A tied target cannot indicate an ordering.
        for x, z, t in zip(a, p, contrast(held, channel), strict=True):
            if not t:
                continue
            pairs["decided"] += 1
            for name, v in [("single", x), ("pool", z)]:
                pairs[name + "_right"] += int(v * t > 0)
                pairs[name + "_tie"] += int(not v)
    return pairs


def inspect(data=None):
    audit_prefix("confirm")
    keys, base, combined, _, info = training() if data is None else data
    if info != validated()["training"]:
        raise ValueError("sample drift")
    summary = {}
    for k in ROLES:
        rules = Cascade(k)
        results = {
            g: {"counts": Counter(), "win": Counter(), "quality": Counter()}
            for g in ("new", "repeat")
        }
        for (path, i), (role, act, group, _, old, _), updated in zip(
            keys, base, combined, strict=True
        ):
            if role != k or len(old) == len(updated[4]):
                continue
            test = None
            if group == "repeat":
                test = score(
                    read(SWITCH / "confirm" / path.name)[1:],
                    i,
                    act,
                    rules,
                    (2, *old.shape[1:]),
                    4,
                )
            stats = results[group]
            stats["counts"].update(
                menus=1, options=old.shape[1], extra=len(old) * old.shape[1]
            )
            for c, label in [(0, "win"), (2, "quality")]:
                stats[label].update(audit_pair(old, updated[4], test, c))
        summary[k] = results
    return summary


if __name__ == "__main__":
    (ROOT / "audit.json").write_text(json.dumps(inspect(), indent=2, allow_nan=False))
