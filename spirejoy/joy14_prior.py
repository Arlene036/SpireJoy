"""Readout-only counterfactual with disjoint opening folds. No live policy selection."""

import json
from collections import defaultdict

import numpy as np

from chord_loss import GAIN, RIDGE, features, preferences
from joy14_rewards import ROOT, load
from junction_data import menu, write
from mesh_fit import comparisons
from pulse_reward import Pulse
from relay_cache import model_for
from tandem_alignment import held
from v9_collect import ROLES

SCALES = (1.0, 0.5, 0.0)


def refit(x, parent, target, fit, test):
    """Only the offset changes. The same learned residual applies to all three offsets."""
    i, j = np.triu_indices(4, 1)
    design = x[fit][:, i] - x[fit][:, j]
    a = design.reshape(-1, x.shape[-1])
    contrast = target[fit][:, i, j].reshape(-1)
    if not (np.isfinite(contrast).all() and (abs(contrast) < 1).all()):
        raise ValueError("invalid targets")
    rhs = GAIN * np.log((1 + contrast) / (1 - contrast))
    cov = a.T @ a + len(a) * RIDGE * np.eye(x.shape[-1])
    w = np.linalg.solve(cov, a.T @ rhs)
    learned = x[test] @ w
    return np.stack([parent[test] * scale + learned for scale in SCALES], axis=1)


def predict(rows):
    import torch

    from loom_batches import collate

    torch.set_num_threads(2)
    model = model_for("binary")
    batch = collate([menu(r) for r, _, _ in rows], None)
    with torch.no_grad():
        x = features(model, batch).numpy()
    parent = batch["z"].numpy().astype(float)
    unique = sorted({int(r["key"].split("-")[1]) for r, _, _ in rows})
    fold = {
        s: j % 4 for j, s in enumerate(np.random.default_rng(1400).permutation(unique))
    }
    ids = np.array([fold[int(r["key"].split("-")[1])] for r, _, _ in rows])
    outputs = {"parent": parent.argmax(1)}
    for col, label in enumerate(("win", "terminal")):
        target = 2 * np.asarray([preferences(y[:, :, col]) for _, y, _ in rows]) - 1
        z = np.full((len(rows), len(SCALES), 4), np.nan)
        for i in range(4):
            test = ids == i
            z[test] = refit(x, parent, target, ~test, test)
        if not np.isfinite(z).all():
            raise ValueError("incomplete cross-fit")
        for i, scale in enumerate(SCALES):
            outputs[f"{label}_{scale}"] = z[:, i].argmax(1)
    return outputs


def interval(diff, openings):
    distinct, inv = np.unique(openings, return_inverse=True)
    sums = np.zeros((len(distinct), diff.shape[1]))
    np.add.at(sums, inv, diff)
    size = np.bincount(inv)
    samples = np.random.default_rng(1401).integers(0, len(size), (5000, len(size)))
    draws = sums[samples].sum(1) / size[samples].sum(1)[:, None]
    return np.stack(
        [diff.mean(0), *np.quantile(draws, [0.025, 0.975], axis=0)], axis=1
    ).tolist()


def main():
    rows = list(comparisons(load()))
    selections = predict(rows)
    ref = json.loads((ROOT / "held.json").read_text())
    p = {h: Pulse(h) for h in ROLES}
    outcomes = defaultdict(list)
    for k, g in held():
        pulse = p[k[0].split("-")[0]]
        high = g["won"] and pulse.target(g) >= pulse.reference["cut"]
        outcomes[k].append([float(g["won"]), float(high)])
    keys = [(r["key"], r["idx"]) for r, _, _ in rows]
    if (
        len(keys) != 160
        or set(keys) != outcomes.keys()
        or sum(map(len, outcomes.values())) != 784
    ):
        raise ValueError("incomplete holdout")
    y = np.array([np.asarray(outcomes[k]).reshape(-1, 4, 2).mean(0) for k in keys])
    result = {}
    for h in (*ROLES, "overall"):
        idx = np.array(
            [
                j
                for j, (k, _) in enumerate(keys)
                if h == "overall" or k.startswith(h + "-")
            ]
        )
        openings = [int(keys[i][0].split("-")[1]) for i in idx]
        uniform = ref["transfer"][h]["uniform_win_joy14"][0]
        if not np.allclose(y[idx].mean((0, 1)), [uniform[0], uniform[2]]):
            raise ValueError("inconsistent held set")
        panel = {k: y[idx, m[idx]] for k, m in selections.items()}
        result[h] = {
            "n": len(idx),
            "methods": {
                k: {
                    "changed": int((m[idx] != selections["parent"][idx]).sum()),
                    "skips": int((m[idx] == 3).sum()),
                    "held": panel[k].mean(0).tolist(),
                }
                for k, m in selections.items()
            },
            "zero_vs_full": {
                k: interval(panel[k + "_0.0"] - panel[k + "_1.0"], openings)
                for k in ("win", "terminal")
            },
        }
    print(result["overall"])
    write(ROOT / "prior.json", result)


if __name__ == "__main__":
    main()
