"""One terminal objective per run. Paired supervision is simulator-only."""

from collections import Counter
from hashlib import sha256

import numpy as np

from loom_cache import cache_path, hashes, inputs
from loom_reward import Loom
from loom_trial import DEV
from prism_cache import ROUTES
from prism_collect import TRAIN, verify
from prism_data import crossfit
from v9_collect import ROLES, TEST, digest, read


def paired_weights(rewards):
    """One signed weight per unordered pair. Abstain on ties or reversals."""
    x = np.asarray(rewards, float)
    if (
        x.ndim != 3
        or x.shape[0] != 2
        or x.shape[2] != 2
        or x.shape[1] < 2
        or not np.isfinite(x).all()
    ):
        raise ValueError("expected two complete continuation streams")
    d = x[:, :, None, :] - x[:, None, :, :]
    w = np.where(d[0] * d[1] > 0, np.sign(d[0]) * np.minimum(abs(d[0]), abs(d[1])), 0.0)
    return np.triu(w.transpose(2, 0, 1), 1).astype(np.float32)


def prepare():
    verify()
    if set(TRAIN) & set(DEV) or (set(TRAIN) | set(DEV)) & set(TEST):
        raise ValueError("overlapping openings")
    stats = Counter()
    fingerprint = sha256()
    data = []
    pos = {}
    for child in (False, True):
        for role, s, paths, root in inputs(child):
            dest = cache_path(role, s, root)
            with np.load(dest, allow_pickle=False) as d:
                if hashes(paths) != d["hashes"].tolist():
                    raise ValueError("changed source")
                fingerprint.update(bytes.fromhex(digest(dest)))
                games = read(paths[0])[int(child) :]
                rule = Loom(role)
                terms = np.array([rule.terms(g) for g in games])
                tag = "suffix" if child else "natural"
                stats.update(
                    {
                        tag: len(games),
                        tag + "_wins": int(terms[:, 0].sum()),
                        tag + "_loop": int((terms[:, 3] > 0).sum()),
                    }
                )
                n, token = d["n"], d["tokens"]
                a, t = np.r_[0, n.cumsum()], np.r_[0, token.cumsum()]
                x, kind, at, z, h, acts, temp, route, ids, idx = (
                    d[k]
                    for k in (
                        "x",
                        "kind",
                        "pos",
                        "logit",
                        "state",
                        "action",
                        "temp",
                        "route",
                        "game",
                        "idx",
                    )
                )
                if child:
                    parent = pos[role, s, root]
                    m = len(parent["z"])
                    if (
                        len(terms) != 2 * m
                        or parent["pair"] is not None
                        or parent["route"] != 0
                    ):
                        raise ValueError("bad parent")
                    pair = paired_weights(terms[:, :2].reshape(2, m, 2))
                    parent["pair"] = pair
                    stats.update(
                        menus=1,
                        options=m,
                        pairs=m * (m - 1) // 2,
                        win_pairs=np.count_nonzero(pair[0]),
                        rule_pairs=np.count_nonzero(pair[1]),
                    )
                for i in range(len(n)):
                    j = ids[i]
                    p = slice(a[i], a[i + 1])
                    if (
                        not games[j]["start"] <= idx[i] < games[j]["end"]
                        or not 0 <= acts[i] < n[i]
                        or not (at[p] < token[i]).all()
                    ):
                        raise ValueError("bad row")
                    row = {
                        "x": x[t[i] : t[i + 1]],
                        "kind": kind[p],
                        "at": at[p],
                        "z": z[p],
                        "state": h[i],
                        "action": acts[i],
                        "route": route[i],
                        "hero": ROLES.index(role),
                        "temp": temp[i],
                        "target": terms[j, :2],
                        "fold": s % 4,
                        "pair": None,
                        "child": child,
                    }
                    if not child and route[i] == 0:
                        pos[role, s, idx[i]] = row
                    data.append(row)
                    stats[tag + "_" + ROUTES[route[i]]] += 1
    for k in range(3):
        for hero in range(2):
            group = [r for r in data if r["route"] == k and r["hero"] == hero]
            y = np.array([r["target"] for r in group])
            pred = crossfit(
                np.stack([r["state"] for r in group]),
                np.array([r["fold"] for r in group]),
                y,
            )
            adv = y - pred
            adv /= np.maximum(1e-6, np.sqrt(np.mean(adv**2, axis=0)))
            for child, mass in ((False, 0.7), (True, 0.3)):
                indices = [i for i, r in enumerate(group) if r["child"] == child]
                if not indices:
                    raise ValueError("empty training group")
                for i in indices:
                    group[i].update(adv=adv[i], weight=mass / len(indices) / 2)
    return data, {
        "stats": {k: int(v) for k, v in stats.items()},
        "fingerprint": fingerprint.hexdigest(),
    }
