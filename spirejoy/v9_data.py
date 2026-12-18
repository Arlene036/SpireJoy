"""Pair menus and decode the on-policy V9 sample. No human data or card rules."""

import struct
from collections import defaultdict
from itertools import permutations

import numpy as np

from v9_collect import read
from v9_score import fights, score, two_scores

FULL_POOLS = (
    "mean_full",
    "mean_effect",
    "mean_curve",
    "mean_blend",
    "mean_chain",
    "mean_reuse",
)


def decode(path):
    buf = path.read_bytes()
    offset = 0

    def get(fmt, n):
        nonlocal offset
        v = np.frombuffer(buf, fmt, n, offset)
        offset += v.nbytes
        return v

    while offset < len(buf):
        n, k, p, dtype, tower, a, cb, i, take = struct.unpack_from("<9I", buf, offset)
        offset += 36
        if not (0 < k <= 64 and a < k and tower <= 1 and n and take <= 1):
            raise ValueError("bad row header")
        yield {
            "n_tok": n,
            "n_classes": k,
            "n_pool": p,
            "dtype": dtype,
            "is_combat": bool(tower),
            "a": a,
            "row": cb,
            "index": i,
            "sample": bool(take),
            "cat": get("<i2", 32 * n).reshape(n, 32),
            "cont": get("<f2", 210 * n).reshape(n, 210),
            "sec": get("u1", n),
            "tok_flags": get("u1", n),
            "cls_tok": get("<u2", k),
            "cls_kind": get("u1", k),
            "pool_tok": get("<u2", p),
            "pool_vid": get("<u2", p),
            "pool_w": get("<f2", p),
            "logits": get("<f4", k),
        }


def pairs(grid, alpha):
    w, j = grid[:, :, 0], grid[:, :, 1]
    r = (1 - alpha) * w + alpha * j
    if len(r) != 4 or not np.isfinite(r).all():
        raise ValueError("incomplete grid")
    return [
        (i, j)
        for i, j in permutations(range(r.shape[1]), 2)
        if ((d := r[:, i] - r[:, j]) > 0).sum() >= 3 and d.mean() >= 0.1 - 1e-12
    ]


def validate(games, rows, states, role, table, *, boss_pool="peak"):
    if boss_pool not in ("peak", "mean", *FULL_POOLS):
        raise ValueError("unknown boss aggregation")
    roots = {}
    by_act = {}
    episodes = []
    cursor = 0
    natural = games[0]
    menus = {i: (act, opts, c) for act, _, opts, c, i in natural["picks"]}
    for seq, g in enumerate(games):
        start, end = g["start"], g["end"]
        if (
            cursor != start
            or sum(g["counts"]) != end - start
            or bool(seq) != ("fork" in g)
        ):
            raise ValueError("trajectory offsets or forced moves inconsistent")
        cursor = end
        # Relabel both the PPO targets and every option in the paired ranking grid.
        if boss_pool == "mean_reuse":
            from v934_reuse import measure

            _, s = measure(g, table, role)
        elif boss_pool == "mean_chain":
            from v931_chain import measure

            _, s = measure(g, table, role)
        elif boss_pool == "mean_blend":
            from v927_blend import measure

            _, s = measure(g, table, role)
        elif boss_pool == "mean_curve":
            from v924_curve import measure

            _, s = measure(g, table, role)
        elif boss_pool == "mean_effect":
            from v923_effect import measure

            _, s = measure(g, table, role)
        else:
            rows_raw = fights(g, k=None) if boss_pool == "mean_full" else fights(g)
            result = score(rows_raw, table, role)
            s = result["S"] if boss_pool == "peak" else two_scores(result, g["won"])[1]
        w = float(g["won"])
        root = None
        if seq:
            root, act, rep, a, n = g["fork"]
            if root not in menus or by_act.setdefault(act, root) != root:
                raise ValueError("unexpected fork root")
            r = rows[root]
            old_act, opts, c = menus[root]
            if not (
                act == old_act
                and n == len(opts) == r["n_classes"]
                and r["dtype"] == 10
                and r["a"] == c
                and 0 <= rep < 4
                and 0 <= a < n
                and not r["is_combat"]
                and list(r["cls_kind"]) == [o[0] for o in opts]
            ):
                raise ValueError("root changed")
            if root not in roots:
                roots[root] = np.full((4, n, 2), np.nan)
            if np.isfinite(roots[root][rep, a, 0]):
                raise ValueError("duplicate intervention")
            roots[root][rep, a] = w, w * s
        episodes.append((start, end, w, w * s, root))
    if set(by_act) != {a for a, _, _, _, _ in natural["picks"]} or cursor != len(
        states
    ):
        raise ValueError("missing act or incomplete states")
    if not all(np.isfinite(grid).all() for grid in roots.values()):
        raise ValueError("missing interventions")
    return episodes, roots


def load_parent(task, table, *, boss_pool="peak"):
    role, _, path = task
    games = read(path)
    data = list(decode(path.with_suffix(".bin")))
    rows = {r["index"]: r for r in data}
    states = np.memmap(
        path.with_suffix(".bin.h"),
        dtype=[("tower", "<u4"), ("h", "<f4", 256)],
        mode="r",
    )
    if len(rows) != len(data) or np.any(states["tower"] > 1):
        raise ValueError("bad state index")
    for i, r in rows.items():
        if r["is_combat"] != states["tower"][i]:
            raise ValueError("wrong route")
    episodes, roots = validate(games, rows, states, role, table, boss_pool=boss_pool)
    return states, rows, episodes, roots


def strata(episodes, rows):
    """Uniform per menu, then per nonempty branch, then per action in a tower."""
    bins = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    ends = np.array([ep[1] for ep in episodes])
    for i, r in rows.items():
        if not r["sample"]:
            continue
        seq = int(np.searchsorted(ends, i, side="right"))
        root = episodes[seq][4]
        bins[r["is_combat"], seq != 0][root][seq].append(i)
    return bins


def sample(bins, budget, rng):
    # Stratified inverse-CDF sampling with a random phase, unbiased and fixed work.
    ix, probs = [], []
    for branches in bins.values():
        for ids in branches.values():
            ix.extend(ids)
            probs.extend([1 / (len(bins) * len(branches) * len(ids))] * len(ids))
    if not ix:
        raise ValueError("empty stratum")
    cuts = np.cumsum(probs)
    cuts[-1] = 1.0
    return np.array(ix)[
        np.searchsorted(cuts, (np.arange(budget) + rng.random()) / budget)
    ]
