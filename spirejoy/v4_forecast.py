"""Predict resource availability for each possible pick. Separate from the locked policy."""

import json
import sys

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

from v2_env import ROLES
from v2_signal import clean, opt
from v4_data import TRAIN, D
from v4_explore import origin
from v4_net import tags
from v4_signal import fights, later
from v4_train import guard

PATH = D / "train" / "forecast.npz"


def projection(p, a):
    """Candidate afterstate using only the permanent cards and relics we know now."""
    table, ids = tags()
    if p["type"] != 10:
        raise ValueError("Reward screens only")
    deck = [ids.get(clean(k), 0) for k, _ in p["deck"]]
    if p["kinds"][a] == 17:
        deck.append(opt(p, a))
    relics = [t[2] for t in p["tokens"] if t[1] == 8]
    # All resource pairs are treated symmetrically. Nothing prescribes their sign.
    n = max(1, len(deck))
    counts = table[deck].sum(0)
    density = counts / n
    supply = counts / np.sqrt(n) + np.log1p(table[relics].sum(0))
    cross = np.outer(supply, supply)
    return np.concatenate(
        (
            [n / 30, p["act"] / 3, p["floor"] / 48],
            np.log1p(counts),
            density,
            supply,
            cross[np.triu_indices(len(supply))],
        )
    )


def fit(x, y, l2):
    center = x.mean(0)
    scale = x.std(0).clip(min=0.05)
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    shape = (z.shape[1], y.shape[1])

    def loss(flat):
        w = flat.reshape(shape)
        logits = z @ w
        cost = (np.logaddexp(0, logits) - y * logits).sum() + l2 * (
            w[1:] ** 2
        ).sum() / 2
        grad = z.T @ (expit(logits) - y)
        grad[1:] += l2 * w[1:]
        return cost, grad.ravel()

    # A half observation per class keeps an all-zero training fold finite.
    none = np.zeros((2, z.shape[1]))
    none[:, 0] = 1
    z = np.vstack((z, none))
    y = np.vstack((y, np.zeros((1, y.shape[1])), np.ones((1, y.shape[1]))))
    sol = minimize(
        loss,
        np.zeros(np.prod(shape)),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500},
    )
    if not sol.success:
        raise ValueError(sol.message)
    w = sol.x.reshape(shape)
    return np.vstack((w[0] - (center / scale) @ w[1:], w[1:] / scale[:, None]))


def predict(x, w):
    return expit(x @ w[1:] + w[0])


def train():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    meta = json.loads((D / "training.json").read_text())
    save = {}
    for c in ROLES:
        rows = []
        for i, s in enumerate(TRAIN):
            d = origin(meta, c, i, s)
            history = fights(d)
            for p in d["path"]:
                y = later(history, p["seen"])
                if p["type"] == 10 and y is not None:
                    rows.append((projection(p, p["selected"]), y, i % 4))
        x, y, fold = map(np.asarray, zip(*rows, strict=True))
        errors = {}
        for l2 in (1, 10, 100, 1000):
            val = np.zeros_like(y)
            for k in range(4):
                ix = fold != k
                val[~ix] = predict(x[~ix], fit(x[ix], y[ix], l2))
            errors[l2] = float(np.square(y - val).mean())
        penalty = min(errors, key=errors.get)
        save[c] = fit(x, y, penalty)
        save[c + "_base"] = y.mean(0)
        save[c + "_cv"] = np.array(list(errors.values()))
        save[c + "_penalty"] = penalty
        print(c, len(rows), penalty, errors, flush=True)
    np.savez(PATH, **save)


if __name__ == "__main__":
    train()
