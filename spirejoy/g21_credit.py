"""Why do win and terminal-payoff updates agree? Audit stage one on the exact shared data.

Separate return variation, relative rank weights, realized weight changes and movement
on a fixed menu. None of these cosines are gradient estimates.
"""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g8_data import mix
from g17_towers import group
from g19_fit import agreement
from g21_collect import BASE, OUT, ROLES, digest, write
from g21_data import validate as check_data
from g21_fit import readstate, validate


def geometry(x, y):
    a, b = [np.asarray(v, dtype=np.float64).ravel() for v in (x, y)]
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("not paired")
    left, right = np.linalg.norm(a), np.linalg.norm(b)
    return {
        "cosine": float((a @ b) / (left * right)) if left * right else None,
        "norm_win": float(left),
        "norm_joy": float(right),
        "separation": float(np.linalg.norm(b - a)),
    }


def paired(pay, raw):
    """Vectorized form of the two-stream ranking weights, before group normalization."""
    n = len(raw)
    if pay.shape != (2, n, 3):
        raise ValueError("wrong action support")
    mean = pay.mean(0)
    d = pay[:, :, None, :] - pay[:, None, :, :]
    p = np.exp(mix(raw))
    factor = 0.5 + 0.25 * n * (p[:, None] + p[None, :])
    weights = np.maximum(d.mean(0), 0) * agreement(d[0], d[1]) * factor[..., None]
    a, b = weights[:, :, 0], weights[:, :, 2]
    gap = mean[:, None, 0] - mean[None, :, 0]
    return a, b, gap


def evidence(labels, h):
    c = Counter()
    ranks = [[], []]
    returns, suffix = [], []
    for tag, observation in labels.items():
        if not tag.startswith(h + "-"):
            continue
        path = OUT / "start" / (tag + ".gz")
        if digest(path) != observation["files"][0]:
            raise ValueError("trajectory changed")
        with gzip.open(path) as stream:
            g = json.loads(stream.readline())
        scores = {str(i): raw for i, _, _, raw, _, _ in g["kg"]}
        returns.append(observation["natural"])
        for i, v in observation["roots"].items():
            pay = np.asarray(v)
            suffix.extend(pay[0] - pay[1])
            a, b, gap = paired(pay, scores[i])
            ranks[0].extend(a.ravel())
            ranks[1].extend(b.ravel())
            c.update(
                menus=1,
                win_active=int(a.any()),
                joy_active=int(b.any()),
                mass=float(b.sum()),
                tied=float(b[gap == 0].sum()),
                opposite=float(b[gap < 0].sum()),
                agreed=float(b[gap > 0].sum()),
                comparisons=len(v[0]),
            )
    if c["mass"] <= 0 or not np.isclose(
        c["mass"], c["tied"] + c["opposite"] + c["agreed"]
    ):
        raise ValueError("no comparisons")
    r = np.asarray(returns)
    r -= r.mean(0)
    x = np.asarray(suffix)
    return {
        "counts": dict(c),
        "natural_centered": geometry(r[:, 0], r[:, 2]),
        "suffix_by_option": geometry(x[:, 0], x[:, 2]),
        "rank": geometry(*ranks),
        "win_delta_nonzero": int(np.count_nonzero(x[:, 0])),
        "joy_delta_nonzero": int(np.count_nonzero(x[:, 2])),
    }


def shifts():
    models = [readstate(k)["model"] for k in (BASE, "g21_w1", "g21_first")]
    steps = defaultdict(list)
    for k, prior in models[0].items():
        groupname = "draft" if k.startswith("draft_out.") else group(k)
        if groupname not in ("draft", "build", "combat"):
            continue
        if not prior.is_floating_point():
            continue
        steps[groupname].append(
            np.stack([(m[k] - prior).numpy().ravel() for m in models[1:]])
        )
    return {k: geometry(*np.concatenate(vals, axis=1)) for k, vals in steps.items()}


def menus(z, suffix):
    def center(k):
        x = z[k + suffix].astype(np.float64)
        return x - x.mean(1, keepdims=True)

    base, w, j = map(center, ["soft", "w1", "first"])
    a, b, c = (x.argmax(1) for x in (base, w, j))
    return {
        **geometry(w - base, j - base),
        "menus": len(a),
        "joy_win_diff": int(sum(b != c)),
        "joy_base_diff": int(sum(a != c)),
        "win_base_diff": int(sum(a != b)),
        "initial_skip": int(sum(a == 3)),
        "joy_skip": int(sum(c == 3)),
        "win_skip": int(sum(b == 3)),
        "same_switch": int(sum((a != b) & (b == c))),
    }


def main():
    import torch

    torch.set_num_threads(1)
    check_data("start")
    for k in ("g21_first", "g21_w1"):
        validate(k)
    labels = json.loads((OUT / "start" / "labels.json").read_text())
    table = {h: evidence(labels, h) for h in ROLES}
    if sum(t["counts"]["menus"] for t in table.values()) != 256:
        raise ValueError("incomplete")
    report = {"training": table, "weights": shifts()}
    p = OUT / "stage" / "fixed.npz"
    with np.load(p) as z:
        report.update(on=menus(z, ""), off=menus(z, "Off"))
    write(Path("results/graph21-credit.json"), report)


if __name__ == "__main__":
    main()
