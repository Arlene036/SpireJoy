"""Public, permutation-invariant context. No outcome or private features."""

import numpy as np

from g45_features import features


def option(row):
    t = row["cls_tok"]
    if len(t) < 2 or (row["tok_flags"][t] & 4).any():
        raise ValueError("missing public alternatives")
    x = row["cont"].astype(float)
    z = row["logits"]
    if row["dtype"] == 1:
        a = features(row, z)
        # Compare the selected option to alternative previews in this hand.
        v = a[:, [17, 28, 29, 30, 31, 32, 33]]
        other = np.broadcast_to(v, (len(t), *v.shape)).copy()
        other[np.arange(len(t)), np.arange(len(t))] = -np.inf
        return np.column_stack([a, other.max(1), np.tile(v.mean(0), (len(t), 1))]).clip(
            -6, 6
        )
    if row["dtype"] not in (9, 15) or row["sec"][0] != 22 or row["tok_flags"][0] & 4:
        raise ValueError("unexpected public route")
    # Camp option identity is the engine's public action category. No card IDs here.
    main = row["cat"][t, 17]
    room = row["cat"][t, 21]
    return np.column_stack(
        [
            (z - z.max()) / 12,
            np.tile(x[0, 122:136], (len(t), 1)),
            x[t, 146:154],
            room[:, None] == np.arange(11),
            (main[:, None] == np.arange(1574, 1583)) & (row["dtype"] == 15),
        ]
    ).clip(-6, 6)


def menu(row, z):
    take = row["cls_kind"] == 17
    skip = row["cls_kind"] == 18
    if (
        not take.any()
        or skip.sum() != 1
        or row["sec"][0] != 22
        or row["tok_flags"][0] & 4
    ):
        raise ValueError("not an optional draft")
    y = z[take].astype(float)
    w = np.exp(y - y.max())
    p = w / w.sum()
    edge = np.asarray(row["edge"])[take]
    odds = np.logaddexp.reduce(y) - z[skip][0]
    # Condition on candidate probabilities and relationship strength, never future utility.
    return np.r_[
        row["cont"][0, 122:136],
        (y.max() - y.mean()) / 8,
        p.max(),
        p @ p,
        len(y) / 4,
        p @ edge,
        edge.max(0),
    ].clip(-6, 6), odds
