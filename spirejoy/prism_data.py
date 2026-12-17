"""Complete on-policy trajectories. One payout per run, one gradient per decision."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

import prism_cache
from delta_data import returns
from duet_reward import Duet
from prism_cache import ROUTES, files
from prism_collect import COMBAT_TEMP, DRAFT_TEMP, PERIOD, ROOT, TRAIN, verify
from v9_collect import ROLES, digest, read

FOLDS = 4


def crossfit(state, fold, y):
    """Never fit the state baseline on the current opening. Equal row weight."""
    result = np.zeros_like(y, dtype=float)
    if set(fold) != set(range(FOLDS)):
        raise ValueError("missing opening fold")
    for f in range(FOLDS):
        keep = fold != f
        mean = state[keep].mean(0, dtype=float)
        x = state[keep] - mean
        target = y[keep].mean(0)
        gram = x.T @ x
        lam = max(1e-6, np.trace(gram) / 32)
        w = np.linalg.solve(
            gram + lam * np.eye(gram.shape[0]), x.T @ (y[keep] - target)
        )
        result[~keep] = np.clip((state[~keep] - mean) @ w + target, 0, 1)
    return result


def episode(role, s, rule, fingerprint):
    dest, paths = files(role, s)
    hashes = list(map(digest, paths))
    with np.load(dest, allow_pickle=False) as d:
        if hashes != d["hashes"].tolist() or not np.all(d["errors"] <= 0.003):
            raise ValueError("changed training log")
        for h in [*hashes, digest(dest)]:
            fingerprint.update(bytes.fromhex(h))
        (g,) = read(paths[0])
        terms = [g["won"], rule.base.target(g), rule.target(g)]
        targets = np.array([returns(terms, binary=b) for b in (True, False)])
        sizes = np.diff(d["offsets"])
        if (
            not np.all((sizes > 1) & (d["action"] >= 0) & (d["action"] < sizes))
            or len(d["x"]) != len(d["logit"])
            or sum(sizes) != len(d["x"])
            or not np.isin(d["route"], range(len(ROUTES))).all()
        ):
            raise ValueError("invalid decision alternatives")
        arrays = {
            k: d[k]
            for k in ("x", "state", "action", "temp", "logit", "route", "errors")
        }
        return arrays, sizes, targets, g


def prepare_rows(starts=TRAIN):
    rollout = verify(ready=starts == TRAIN)
    if json.loads((ROOT / "cache/config.json").read_text()) != {
        "rollout": rollout,
        "program": digest(Path(prism_cache.__file__)),
        "temp": [DRAFT_TEMP, COMBAT_TEMP, PERIOD],
    }:
        raise ValueError("stale activation cache")
    fingerprint = sha256()
    pool = defaultdict(lambda: defaultdict(list))
    info = {"by_role": {}, "max_errors": [0.0, 0.0]}
    for role in ROLES:
        rule = Duet(role)
        stats = Counter()
        for j, s in enumerate(starts):
            a, n, target, g = episode(role, s, rule, fingerprint)
            stats.update(
                games=1,
                won=int(g["won"]),
                decisions=g["end"],
                heated=len(g["heated"]),
                alternatives=len(a["x"]),
            )
            info["max_errors"] = np.maximum(info["max_errors"], a["errors"]).tolist()
            for r, name in enumerate(ROUTES):
                rows = a["route"] == r
                num = int(rows.sum())
                stats[name] += num
                dest = pool[name, role]
                alts = np.repeat(rows, n)
                for k in ("x", "logit"):
                    dest[k].append(a[k][alts])
                for k in ("temp", "action", "state"):
                    dest[k].append(a[k][rows])
                dest["n"].append(n[rows])
                dest["fold"].append(np.full(num, j % FOLDS, dtype=int))
                dest["targets"].append(np.tile(target, (num, 1)))
        info["by_role"][role] = dict(stats)
    info["inputs"] = fingerprint.hexdigest()
    return pool, info


def by_route(pool, name):
    """Give each role half the loss on each route. Never weight by card."""
    merged = defaultdict(list)
    checks = {}
    for role in ROLES:
        d = {k: np.concatenate(v) for k, v in pool.pop((name, role)).items()}
        y = d.pop("targets")
        pred = crossfit(d.pop("state"), d.pop("fold"), y)
        residual = y - pred
        rms = np.sqrt(np.mean(residual**2, axis=0))
        checks[role] = {
            "rows": len(y),
            "return_mean_by_row": y.mean(0).tolist(),
            "rms": rms.tolist(),
        }
        d["adv"] = residual / np.maximum(rms, 1e-6)
        d["weight"] = np.full(len(y), 0.5 / len(y))
        for k, v in d.items():
            merged[k].append(v)
    return {k: np.concatenate(v) for k, v in merged.items()}, checks
