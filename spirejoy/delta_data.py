"""Terminal reward and all-option credits for one fixed continuation policy."""

from collections import Counter

import numpy as np

from delta_collect import DEV, FRESH
from duet_data import dataset
from duet_reward import Duet
from v9_collect import TEST


def quality(y):
    """... x (won, Pulse, Duet). No post-game identity or HP inputs."""
    y = np.asarray(y, dtype=float)
    if y.shape[-1:] != (3,) or not np.isfinite(y).all():
        raise ValueError("expected exactly three finite channels")
    w, s, q = np.moveaxis(y, -1, 0)
    if not (np.isin(w, [0, 1]).all() and (y >= 0).all() and (y <= w[..., None]).all()):
        raise ValueError("invalid terminal record")
    return 0.5 * (s**2 + q)


def returns(y, binary):
    q = quality(y)
    w = np.asarray(y)[..., 0]
    return w if binary else 0.2 * w + 0.8 * q


def advantage(grid, binary):
    """One paired estimate per option. Common offsets in a stream cancel out."""
    r = returns(grid, binary)
    if r.ndim != 2 or 0 in r.shape:
        raise ValueError("missing stream or option")
    return (r - r.mean(axis=1, keepdims=True)).mean(axis=0)


def training():
    keys = []
    sample, menus, guards, info = dataset(
        scorer=Duet, observe_menu=lambda p, i: keys.append((p.stem, i))
    )
    groups = [int(name.split("-")[1]) for name, _ in keys]
    if len(set(keys)) != len(menus) or set(groups).intersection([*FRESH, *DEV, *TEST]):
        raise ValueError("overlapping openings or duplicated menu")
    if any(
        k[1] != m[3]["index"] or not k[0].startswith(m[0] + "-")
        for k, m in zip(keys, menus, strict=True)
    ):
        raise ValueError("menu identity mismatch")
    for rows in sample.values():
        for row in rows:
            v = row["outcome"]
            row["outcome"] = np.array([v[0], v[1], quality(v)])
    strata = Counter(len(m[4]) for m in menus)
    info.update(
        parents=len({k for k, _ in keys}),
        seed_indices=len(set(groups)),
        forks=sum(len(g) * g.shape[1] for *_, g, _ in menus),
        streams={str(k): v for k, v in sorted(strata.items())},
    )
    return sample, menus, guards, np.array(groups), info
