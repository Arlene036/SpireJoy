"""Decompose the initial PPO derivative in sampled logit space. No network updates."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import encode
from g117_objective import decode_trial
from g122_collect import gather
from g122_focus import rewards as contrast
from g122_salt import switch
from g122_train import rewards
from v8_collect import digest

TERMS = ("win", "top4", "mean", "clear", "cleared_joy")
OUT = Path("results/graph122-credit.json")


def parts(t):
    w, j, c = t["won"], t["J"], t["clear"]
    k = (2 * t["terminal"] - w - 0.1 * j) / 0.9
    if not -1e-8 <= k <= 1.00000001:
        raise ValueError("invalid top-four term")
    return [0.25 * w, 0.225 * k, 0.025 * j, 0.25 * c, 0.25 * c * t["joy"]]


def split(group):
    y = np.array([parts(t) for t in group])
    a = (y - y.mean(0)) * len(y) / (len(y) - 1)
    if not np.allclose(a.sum(1), rewards(group), atol=1e-10):
        raise ValueError("inconsistent advantage")
    return a


def within_outcome(a, group):
    clear = np.array([t["clear"] for t in group])
    residual = a.sum(1)
    for value in (0, 1):
        mask = clear == value
        if mask.any():
            residual[mask] -= residual[mask].mean()
    return residual


def summarize(rows):
    x = np.asarray(rows)
    effort = x[:, 0]
    a = x[:, 2:-2]
    residual = x[:, -2]
    clear = x[:, -1]
    total = a.sum(1)
    g = total**2 * effort
    if not (g.sum() > 0):
        raise ValueError("flat panel")
    shares = ((total * effort) @ a) / g.sum()
    if not np.isclose(shares.sum(), 1):
        raise ValueError("bad decomposition")

    def ratio(delta):
        return float((delta**2 * effort).sum() / g.sum())

    return {
        "clear_cosine": float(shares[3] / np.sqrt(ratio(a[:, 3])))
        if ratio(a[:, 3]) > 0
        else None,
        "residual_ratio": ratio(residual),
        "cleared_residual": ratio(clear * residual),
        "n": len(rows),
        "extreme": int(x[:, 1].sum()),
        "direction": dict(zip(TERMS, shares.tolist(), strict=True)),
        "mixed_clear_mass": float(g[a[:, 3] != 0].sum() / g.sum()),
        "sharp_mass": float(g[x[:, 1] > 0].sum() / g.sum()),
        "effective_rows": float(g.sum() ** 2 / (g @ g)),
    }


def measure(both=False):
    data = defaultdict(list)
    extra = defaultdict(list)
    roots = defaultdict(int)
    for t, group in gather():
        a0 = split(group)
        af = a0.copy()
        af[:, 4] += contrast(group) - rewards(group)
        roots[t["hero"]] += int(np.max(abs(af - a0)) > 1e-10)
        other = within_outcome(af, group)
        for i, (a, u, d) in enumerate(
            zip(a0, group, within_outcome(a0, group), strict=True)
        ):
            for r, _ in decode_trial(u):
                z = r["logits"].astype(float)
                p = np.exp(z - z.max())
                p /= p.sum()
                sharp = int(max(p) >= 0.995)
                p[r["a"]] -= 1
                data[t["hero"]].append([p @ p, sharp, *a, d, u["clear"]])
                if both:
                    extra[t["hero"]].append(
                        [p @ p, sharp, *af[i], other[i], u["clear"]]
                    )
    doc = {h: summarize(rows) for h, rows in data.items()}
    if both:
        return doc, {
            h: summarize(rows) | {"changed": roots[h]} for h, rows in extra.items()
        }
    return doc


def report():
    fixed, focus = measure(True)
    d = {"code": digest(Path(__file__)), "fixed": fixed, "focus": focus}
    with switch():
        d["varied"] = measure()
    return d


if __name__ == "__main__":
    OUT.write_text(encode(report()) + "\n")
