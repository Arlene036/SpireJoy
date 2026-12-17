"""Check simulated pair labels on two fresh conditional policy streams.

Use the predeclared split of whole shards. Never select individual parents,
actions, characters or continuation paths by outcome. This is a diagnostic
for planning the next fit and is independent of the released model gates.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256

import numpy as np

from loom_cache import SHARDS
from loom_data import paired_weights
from loom_reward import Loom
from prism_collect import ROOT as DISCOVERY
from prism_collect import TRAIN, actors
from prism_forks import BINARY as FIRST
from prism_forks import schedule
from span_audit import remaining
from span_confirm import BINARY
from span_data import ROOT
from v9_collect import digest, read


def replay_votes(grid):
    x = np.asarray(grid, float)
    if (
        x.ndim != 3
        or x.shape[0] != 4
        or x.shape[2] != 2
        or not np.isin(x[:, :, 0], [0, 1]).all()
        or not ((x[:, :, 1] >= 0) & (x[:, :, 1] <= x[:, :, 0])).all()
    ):
        raise ValueError("bad outcome grid")
    votes = paired_weights(x[:2])
    counts = Counter(menus=1, options=x.shape[1])
    for label, index, only_wins in (
        ("win", 0, False),
        ("rule", 1, False),
        ("both_won", 1, True),
    ):
        board = votes[index]
        i, j = np.nonzero(board)
        if only_wins:
            mask = (x[:2, i, 0] * x[:2, j, 0]).all(axis=0)
            i, j = i[mask], j[mask]
        if not len(i):
            continue
        sign = np.sign(board[i, j])
        diff = (x[:, i, index] - x[:, j, index]) * sign
        if not (diff[:2] > 0).all():
            raise ValueError("unordered label")
        held = diff[2:]
        counts[label + "_pairs"] += len(i)
        counts[label + "_menus"] += 1
        counts[label + "_both_right"] += int((held > 0).all(axis=0).sum())
        counts[label + "_both_wrong"] += int((held < 0).all(axis=0).sum())
        counts[label + "_higher"] += int((held.mean(axis=0) > 0).sum())
        counts[label + "_lower"] += int((held.mean(axis=0) < 0).sum())
        counts[label + "_initial"] += float(diff[:2].mean())
        counts[label + "_new"] += float(held.mean())
        counts[label + "_new_win"] += float(((x[2:, i, 0] - x[2:, j, 0]) * sign).mean())
    return counts


def evaluate(shards, *, observe=None):
    counts = Counter()
    fingerprint = sha256()
    policy = [digest(p) for p in actors()]
    programs = [digest(FIRST), digest(BINARY)]
    for a, b in shards:
        folders = [
            base / f"{a}-{b - 1}"
            for base in (DISCOVERY / "continuations", ROOT / "confirm")
        ]
        targets = schedule(range(a, b))
        for folder, program in zip(folders, programs, strict=True):
            if (
                json.loads((folder / "config.json").read_text())
                != ["sweep", program, *policy, list(TRAIN[a:b])]
                or json.loads((folder / "summary.json").read_text())["program"]
                != program
                or json.loads((folder / "roots.json").read_text()) != targets
            ):
                raise ValueError("unexpected actor or schedule")
        for key, i in targets.items():
            role, _ = key.split("-")
            files = [p / (key + ".gz") for p in folders]
            (parent, *first), (repeat, *more) = map(read, files)
            for p in files:
                fingerprint.update(bytes.fromhex(digest(p)))
            if parent != repeat:
                raise ValueError("different natural trajectory")
            ((act, _, opts, _, _),) = [r for r in parent["picks"] if r[-1] == i]
            n = len(opts)
            games = first + more
            if len(first) != 2 * n or [g["fork"] for g in games] != [
                [i, act, t, j, n] for t in range(4) for j in range(n)
            ]:
                raise ValueError("stream leakage or incomplete menu")
            rule = Loom(role)
            grid = np.array([rule.terms(g)[:2] for g in games]).reshape(4, n, 2)
            counts.update(replay_votes(grid))
            if observe is not None:
                observe(key, i, rule, games, grid)
    if tuple(shards) == SHARDS and (counts["rule_pairs"], counts["win_pairs"]) != (
        45,
        5,
    ):
        raise ValueError("training label mismatch")
    means = {}
    for k in ("win", "rule", "both_won"):
        m = counts[k + "_menus"]
        if m:
            means[k] = {
                q: counts.pop(k + "_" + q) / m for q in ("initial", "new", "new_win")
            }
    return {
        "counts": counts,
        "mean_per_informative_menu": means,
        "inputs": fingerprint.hexdigest(),
        "actors": policy,
        "programs": programs,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=["fit", "other"])
    a = cli.parse_args()
    d = evaluate(SHARDS if a.split == "fit" else remaining())
    (ROOT / ("confirm-" + a.split + ".json")).write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    print(d["counts"])
