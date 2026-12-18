"""Construct the common training table. Do not read the audit-only continuations."""

import json

import numpy as np

from g8_data import score
from g9_collect import BASE, ROLES, digest, read
from g11_extra import merged
from g12_collect import MORE, OUT, TRAIN_REPS, check, plan, protocol
from joyrm.joy16 import Joy16RewardModel


def combine(original, added):
    extra = np.asarray(added)
    if (
        extra.shape != (2, *original.shape)
        or original.ndim != 2
        or original.shape[-1] != 2
    ):
        raise ValueError("expected two complete streams per legal action")
    return 0.5 * (original + extra.mean(0))


def data12(data):
    plans = plan()
    if json.loads((OUT / "sampling.json").read_text()) != protocol(plans):
        raise ValueError("adaptive fork schedule drift")
    parts, pay, pairs, meta = merged(data)
    judge = Joy16RewardModel()
    more = {}
    for key, entry in plans.items():
        h, s = key.split("-")
        i = entry["idx"]
        idx = ((ROLES.index(h), int(s)), i)
        f = MORE / (key + ".gz")
        more[key] = digest(f)
        rows = read(f)
        check(read(BASE / f.name)[0], i, rows, TRAIN_REPS)
        pairs[idx] = combine(
            pairs[idx], np.array([score(b, judge) for b in rows]).reshape(2, -1, 2)
        )
    return (
        parts,
        pay,
        pairs,
        {**meta, "adaptive": more, "sampling": digest(OUT / "sampling.json")},
    )
