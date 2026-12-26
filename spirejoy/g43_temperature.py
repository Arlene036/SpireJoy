"""Post hoc diagnostic. Match mean entropy without using a reward in the fit."""

import numpy as np

from g33_fixed import interval, prob


def entropy(p):
    return -p[p > 0] @ np.log(p[p > 0])


def fit(logits, target):
    def mean(t):
        return float(np.mean([entropy(prob(z / t)) for z in logits]))

    lo, hi = 0.001, 10000.0
    if not mean(lo) <= target <= mean(hi):
        raise ValueError("unreachable entropy")
    for _ in range(42):
        mid = (lo * hi) ** 0.5
        if mean(mid) < target:
            lo = mid
        else:
            hi = mid
    return hi


def matched(menus, base, test):
    logits = [d[1]["raw"] + d[1]["edge"] for d in base]
    target = float(np.mean([entropy(d[1]["p"]) for d in test]))
    temp = fit(logits, target)
    scaled = [prob(z / temp) for z in logits]
    after = float(np.mean([entropy(p) for p in scaled]))
    if abs(target - after) > 1e-8:
        raise ValueError("entropy gap")
    returns = []
    pair_acc = []
    stable = 0
    disagree = 0
    for m, control, plain, row in zip(menus, base, scaled, test, strict=True):
        v = np.asarray(m["values"])[1:]
        q = 0.5 * (v[:, :, 2] + v[:, :, 5])
        p = row[1]["p"]
        c = control[1]["p"]
        if c.argmax() != plain.argmax():
            raise ValueError("temperature changed argmax")
        returns.append(
            [(p - plain) @ q.mean(0), (p - c) @ q.mean(0), 0.5 * abs(p - plain).sum()]
        )
        i, j = np.where(((q[:, :, None] - q[:, None, :]) > 1e-9).all(0))
        if len(i):
            stable += 1
            pair_acc.append(
                0.5 * float((np.sign(p[i] - p[j]) - np.sign(c[i] - c[j])).mean())
            )
        disagree += int(p.argmax() != plain.argmax())
    return {
        "n": len(menus),
        "top_changes": disagree,
        "eligible": stable,
        "entropy_before": float(np.mean([entropy(d[1]["p"]) for d in base])),
        "entropy_target": target,
        "entropy_matched": after,
        "T": temp,
        "difference_pairs": interval(pair_acc),
        **{
            k: interval(col)
            for k, col in zip(
                ("q_vs_matched", "q_vs_base", "tv"), np.array(returns).T, strict=True
            )
        },
    }
