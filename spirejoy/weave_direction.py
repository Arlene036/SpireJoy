"""Training-only stability audit for the first gradient of the reward-menu readout.

Split at opening level before fitting any baseline. Each side retains four
independent folds for cross-fitting. A split is descriptive, not a new trial.
No resulting vector is used to train or select a model.
"""

import json

import numpy as np

from axis_rollout import OPENINGS
from prism_data import crossfit
from relay_cache import model_for
from relay_data import targets
from span_data import unpack
from v9_collect import ROLES
from weave_capture import ROOT
from weave_fit import check_comparator, updated


def extract():
    import torch

    from loom_batches import collate
    from loom_net import forward

    torch.set_num_threads(2)
    parts, x, stats = targets("binary", OPENINGS)
    check_comparator(stats)
    updated(parts, x, stats)
    shots = []
    cursor = 0
    for j, (path, n) in enumerate(parts):
        section = slice(cursor, cursor + n)
        hero = j // len(OPENINGS)
        opening = j % len(OPENINGS)
        if not (
            np.all(x["hero"][section] == hero)
            and np.all(x["fold"][section] == OPENINGS[opening] % 4)
        ):
            raise ValueError("wrong opening")
        for i, row in enumerate(unpack(path, x["target"][section], np.ones(n))):
            if x["route"][cursor + i] == 0:
                row["route"] = 0
                row["x"] = row["x"].copy()
                shots.append((opening, row))
        cursor += n
    model = model_for("binary")
    features = []

    def retain(module, inputs):
        features.append(inputs[0])

    handle = model.draft_out.register_forward_pre_hook(retain)
    vectors = []
    try:
        with torch.no_grad():
            for start in range(0, len(shots), 48):
                b = collate([r for _, r in shots[start : start + 48]], None)
                z, _ = forward(model, b)
                if len(features) != 1 or (z - b["z"]).abs().max().item() > 0.003:
                    raise ValueError("changed actions")
                h = features.pop().double()
                p = z.double().softmax(-1)
                # derivative of log policy wrt the shared 256-to-1 weight
                chosen = h[torch.arange(len(p)), b["action"]]
                v = (chosen - (p[..., None] * h).sum(1)) / b["temp"][:, None]
                vectors.append(v.numpy())
    finally:
        handle.remove()
    draft = x["route"] == 0
    d = {k: v[draft] for k, v in x.items()}
    d["opening"] = np.array([i for i, _ in shots])
    d["score"] = np.concatenate(vectors)
    if not np.isfinite(d["score"]).all() or len(d["score"]) != sum(draft):
        raise ValueError("invalid gradients")
    return d, stats["fingerprint"]


def split(folds, rng):
    selected = np.zeros(len(folds), dtype=bool)
    if set(folds) != set(range(4)):
        raise ValueError("missing fold")
    for f in range(4):
        idx = np.flatnonzero(folds == f)
        if len(idx) < 2 or len(idx) % 2:
            raise ValueError("imbalanced split")
        selected[rng.permutation(idx)[: len(idx) // 2]] = True
    return selected


def slopes(d, selected):
    result = []
    for hero in range(len(ROLES)):
        use = (d["hero"] == hero) & selected[d["opening"]]
        y = d["target"][use]
        a = y - crossfit(d["state"][use], d["fold"][use], y)
        a /= np.maximum(np.sqrt((a**2).mean(axis=0)), 1.0e-6)
        result.append((a.T @ d["score"][use]) / len(a))
    return np.stack([*result, np.mean(result, axis=0)])


def cos(a, b):
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    if np.any(denom <= 0):
        raise ValueError("empty direction")
    return (a * b).sum(axis=-1) / denom


def summarize(x):
    return {
        "positive": int((x > 0).sum()),
        "quantiles": np.quantile(x, [0.1, 0.5, 0.9]).tolist(),
    }


def residuals(directions):
    """Project the rule gradient off the win gradient within the given split."""
    w, r = directions[:, 0], directions[:, 1]
    if np.any((w * w).sum(1) == 0):
        raise ValueError("zero reference gradient")
    projection = (w * r).sum(1) / (w * w).sum(1)
    return r - projection[:, None] * w


def audit(d, stamp):
    rng = np.random.default_rng(3517)
    folds = np.asarray(OPENINGS) % 4
    whole = slopes(d, np.ones(len(OPENINGS), dtype=bool))
    trials = []
    for _ in range(64):
        use = split(folds, rng)
        a, b = slopes(d, use), slopes(d, ~use)
        trials.append(np.column_stack((cos(a, b), cos(residuals(a), residuals(b)))))
    trials = np.array(trials)
    return {
        "fingerprint": stamp,
        "menus": len(d["opening"]),
        "openings": len(OPENINGS),
        "splits": len(trials),
        "quantiles": [0.1, 0.5, 0.9],
        "groups": {
            role: {
                "objectives_cosine": float(cos(whole[j, 0], whole[j, 1])),
                **{
                    label: summarize(trials[:, j, k])
                    for k, label in enumerate(("binary", "weave", "orthogonal"))
                },
            }
            for j, role in enumerate((*ROLES, "equal_heroes"))
        },
    }


if __name__ == "__main__":
    result = audit(*extract())
    print(result, flush=True)
    (ROOT / "direction.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
