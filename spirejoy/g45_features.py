"""Public tactical and draft features for the residual scorer. No future or action labels."""

from functools import cache

import numpy as np


@cache
def content():
    from ppo.e2e import content_prior

    t = content_prior.table().astype(np.float32)
    return t / np.maximum(1.0, np.linalg.norm(t, axis=1, keepdims=True))


def features(r, logits, *, graph=True):
    tok = r["cls_tok"]
    data = r["cont"].astype(np.float32)
    if (r["tok_flags"][tok] & 4).any():
        raise ValueError("hidden candidate")
    k = r["cls_kind"]
    raw = (logits - np.max(logits)) / 12
    if r["dtype"] == 10:
        if r["sec"][0] != 22 or r["tok_flags"][0] & 4:
            raise ValueError("missing run context")
        base = data[0, [122, 123, 124, 129, 130]]
        ids = r["cat"][tok, 17].astype(int)
        x = np.asarray(r["edge"], np.float32)
        if not graph:
            x = np.zeros_like(x)
        return (
            np.column_stack(
                [raw, k == 18, np.tile(base, (len(k), 1)), content()[ids], x]
            )
            .astype(np.float32)
            .clip(-6.0, 6.0)
        )
    if r["dtype"] != 1:
        raise ValueError("unexpected decision")
    (state,) = np.flatnonzero((r["sec"] == 0) & ((r["tok_flags"] & 4) == 0))
    sc = data[state, [18, 21, 22, 25, 27, 28, 32, 33, 34, 38, 39]]
    opt = data[tok]
    target = opt[:, 63] * 100
    dmg = np.where(target > 0, opt[:, 64], opt[:, 16]) * 30
    block = opt[:, 17] * 20
    incoming = sc[-1] * 50
    usable = np.minimum(incoming, block)
    kill = (target > 0) & (dmg + 0.05 >= target)
    effective = np.where(target > 0, np.minimum(dmg, target), dmg)
    return (
        np.column_stack(
            [
                raw,
                np.tile(sc, (len(k), 1)),
                k == 1,
                k == 2,
                k == 3,
                k == 4,
                k == 5,
                opt[:, [0, 1, 2, 3, 9, 10, 16, 17, 62, 63, 64]],
                effective / 10,
                kill,
                usable / 5,
                (block - usable) / 5,
                (incoming - usable) / 20,
                (block > 0) & (incoming > 0),
            ]
        )
        .astype(np.float32)
        .clip(-6.0, 6.0)
    )
