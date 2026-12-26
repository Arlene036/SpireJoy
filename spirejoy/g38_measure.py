"""One-action diagnostics. Never used to produce targets or pick a checkpoint."""

import numpy as np

from g33_fixed import interval, prob
from g36_probe import split_gap


def sensitivity(menus, records):
    better = []
    chance = []
    best = []
    take = []
    gain = []
    regret = []
    diff = []
    predicted = []
    flips = []
    for m, r in zip(menus, records, strict=True):
        opts = m["opts"]
        z = r[1]
        p = z["p"]
        v = np.asarray(m["values"])[1:]
        q = 0.5 * (v[:, :, 2] + v[:, :, 5])
        price = q.mean(0)
        gain.append(float(price @ p - price.mean()))
        regret.append(float(price.max() - price @ p))
        if not any(a == 18 for a, _ in opts):
            continue
        if [a for a, _ in opts] != [17, 17, 17, 18]:
            raise ValueError("unfamiliar skip menu")
        preferred = int(p[:-1].argmax())
        conditional = prob(z["raw"][:-1] + z["edge"][:-1])
        better.append(q[:, -1] - q[:, preferred])
        best.append(price[-1] - price[:-1].max())
        take.append(price[-1] - price[:-1] @ conditional)
        chance.append(p[-1])
        predicted.append(int(z["top"] == 3))
        flips.append(int(z["top"] != r[0]["top"]))
        diff.append(price[-1] - price[:-1].mean())
    advantage = np.asarray(better)
    p = np.array(chance)
    mean = advantage.mean(1)
    pos, neg = mean > 1e-9, mean < -1e-9
    return {
        "menus": len(chance),
        "skip_top": sum(predicted),
        "swap": sum(flips),
        "mean_skip": interval(chance),
        "skip_vs_average": int((np.array(diff) > 1e-9).sum()),
        "skip_vs_top": int(pos.sum()),
        "skip_vs_top_all": int((advantage > 1e-9).all(1).sum()),
        "skip_vs_best_return": int((np.array(best) > 1e-9).sum()),
        "skip_if_better": interval(p[pos]),
        "skip_if_worse": interval(p[neg]),
        "response": split_gap(p[pos | neg], pos[pos | neg]),
        "over_constant": interval((p - p.mean()) * np.asarray(take)),
        "over_uniform": interval(gain),
        "estimated_gap": interval(regret),
    }


def projection(current, base):
    """Pooled regression without menu intercepts. Resample menus, not offers."""
    vals = []
    for x, y in zip(current, base, strict=True):
        a, b = x[0], y[0]
        if not np.allclose(a["edge"], b["edge"]):
            raise ValueError("different graph features")
        f = a["edge"] - a["edge"].mean()
        if f @ f <= 1e-12:
            continue
        d = a["raw"] - b["raw"]
        vals.append([f @ d, f @ f, f @ (a["p"] - b["p"])])
    if not vals:
        return {"supported": 0}
    src = np.array(vals)
    rng = np.random.default_rng(3801)
    samples = src[rng.integers(0, len(src), size=(5000, len(src)))].sum(1)
    slope = samples[:, 0] / samples[:, 1]
    return {
        "supported": len(src),
        "slope": [
            float(src[:, 0].sum() / src[:, 1].sum()),
            *np.quantile(slope, [0.025, 0.975]).tolist(),
        ],
        "shift": interval(src[:, 2]),
    }


def compare(current, base):
    rows = [(x[0], y[0]) for x, y in zip(current, base, strict=True)]
    return {
        "swaps": sum(int(x["top"] != y["top"]) for x, y in rows),
        "tv": interval([0.5 * abs(x["p"] - y["p"]).sum() for x, y in rows]),
        "value": interval([x["value"][0] - y["value"][0] for x, y in rows]),
        **projection(current, base),
    }
