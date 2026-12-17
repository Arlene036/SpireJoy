"""Cold-start Adam on a complete, one-source batch of fresh natural episodes."""

import json
from collections import Counter
from hashlib import sha256

import numpy as np

from axis_rollout import OPENINGS
from axis_rollout import ROOT as DATA
from loom_reward import Loom
from prism_cache import ROUTES
from prism_data import crossfit
from relay_cache import manifest, paths
from span_data import Stream, unpack
from v9_collect import ROLES, digest, read


def centered(x):
    """Held-out opening baseline, separate by hero and route. Equal mass per hero."""
    target = x["target"]
    adv = np.empty_like(target, dtype=float)
    weight = np.zeros(len(target))
    for k in range(3):
        for hero in range(2):
            use = (x["route"] == k) & (x["hero"] == hero)
            if not use.any():
                raise ValueError("empty group")
            y = target[use]
            residual = y - crossfit(x["state"][use], x["fold"][use], y)
            adv[use] = residual / np.maximum(
                1e-6, np.sqrt(np.mean(residual**2, axis=0))
            )
            weight[use] = 0.5 / use.sum()
    if not (np.isfinite(adv).all() and (weight > 0).all()):
        raise ValueError("invalid row weights")
    return adv, weight


def targets(label, openings):
    source = manifest(label)
    blocks = []
    parts = []
    stamp = sha256()
    records = {}
    for hero, role in enumerate(ROLES):
        rule = Loom(role)
        counts = Counter()
        for s in openings:
            files, path = paths(label, role, s)
            (game,) = read(files[0])
            pair = rule.terms(game)[:2]
            stamp.update(bytes.fromhex(digest(path)))
            with np.load(path, allow_pickle=False) as d:
                if d["stamp"].tolist() != source + list(map(digest, files)):
                    raise ValueError("stale cache")
                route = d["route"]
                n = len(route)
                if not (
                    np.isin(route, [0, 1, 2]).all()
                    and (d["n"] > 1).all()
                    and np.all((0 <= d["action"]) & (d["action"] < d["n"]))
                    and np.all(np.diff(d["idx"]) > 0)
                    and 0 <= d["idx"][0] <= d["idx"][-1] < game["end"]
                ):
                    raise ValueError("invalid decision sample")
                blocks.append(
                    {
                        "state": d["state"],
                        "route": route,
                        "target": np.tile(pair, (n, 1)),
                        "fold": np.full(n, s % 4),
                        "hero": np.full(n, hero),
                    }
                )
                parts.append((path, n))
                counts.update(games=1, won=int(pair[0]), decisions=game["end"])
                counts.update(
                    {k: int((route == i).sum()) for i, k in enumerate(ROUTES)}
                )
        records[role] = dict(counts)
    stats = {"fingerprint": stamp.hexdigest(), "source": source, "roles": records}
    return parts, {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}, stats


def stream(label, folder, *, preview=False):
    openings = OPENINGS[:4] if preview else OPENINGS
    parts, x, stats = targets(label, openings)
    if not preview:
        audit = json.loads((DATA / ("next-" + label + ".json")).read_text())
        if [audit["program"], *audit["actors"]] != stats["source"][:4]:
            raise ValueError("wrong behavior source")
        for role, values in stats["roles"].items():
            if any(
                audit["counts"][role][k] != values[k]
                for k in ("games", "won", "decisions")
            ):
                raise ValueError("wrong sample counts")
    adv, weights = centered(x)
    route = x["route"]
    del x
    cursor = 0
    batches = Stream([])
    pending = [[] for _ in ROUTES]
    for path, n in parts:
        region = slice(cursor, cursor + n)
        for k, row in zip(
            route[region], unpack(path, adv[region], weights[region]), strict=True
        ):
            row["route"] = int(k)
            pending[k].append(row)
        cursor += n
        for rows in pending:
            if len(rows) >= 3000:
                batches.write(folder, rows)
    for rows in pending:
        if rows:
            batches.write(folder, rows)
    if cursor != len(weights):
        raise ValueError("lost rows")
    return batches, stats
