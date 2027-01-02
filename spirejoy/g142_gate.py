"""Candidate-local graph calibration, shared across characters and card identities."""

import json

import numpy as np

from g26_eval import encode
from g27_graph import COEFS
from g92_match import project

FIELDS = (
    "gap",
    "groups",
    "order",
    "source_count",
    "supply",
    "covered",
    "uncovered_gap",
    "supply_gap",
    "copies",
    "act",
    "score_deficit",
    "bonus_deficit",
    "intercept",
)
W = np.asarray(COEFS["strong"], float)


def features(z, edge, cards):
    z = np.asarray(z, dtype=float)
    x = np.asarray(edge, dtype=float)
    cards = np.asarray(cards, bool)
    if (
        x.shape != (*z.shape, 10)
        or cards.shape != z.shape
        or z.ndim != 1
        or np.any(x[~cards])
        or not np.isfinite(z).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError("malformed graph menu")
    if not cards.any():
        return np.zeros((len(z), len(FIELDS)))
    b = x @ W
    return np.column_stack(
        [
            x,
            (z - z[cards].max()).clip(-3, 0),
            (b - b[cards].max()).clip(-2, 0),
            np.ones_like(z),
        ]
    )


def scale(z, edge, cards, weights):
    if weights is None:
        return np.ones(len(z))
    p = np.asarray(weights, float)
    if p.shape != (len(FIELDS),) or not np.isfinite(p).all():
        raise ValueError("invalid multiplier")
    return 2 / (1 + np.exp(-np.clip(features(z, edge, cards) @ p, -80.0, 80.0)))


def probabilities(z, edge, cards, weights):
    cards = np.asarray(cards, bool)
    return project(z, edge, cards, scale(z, edge, cards, weights))


def export(base, target, weights=None, bare=False):
    source = json.loads(base.read_text())
    if (
        not np.allclose(source["coefficients"], W, atol=1e-7, rtol=0)
        or "gate142" in source
        or "input138" not in source
    ):
        raise ValueError("invalid graph input")
    if weights is None:
        source["coefficients"] = [0.0] * 10
        if bare:
            del source["input138"]
    else:
        if bare or len(weights) != len(FIELDS) or not np.isfinite(weights).all():
            raise ValueError("wrong parameter count")
        source["gate142"] = list(weights)
    text = encode(source) + "\n"
    if target.exists() and target.read_text() != text:
        raise ValueError("different graph weights")
    if not target.exists():
        tmp = target.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(target)
