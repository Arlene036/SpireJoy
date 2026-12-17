"""Audit post-training ranks at the same initial decision under the old rollout policy.

Unseen continuations are new outcome replicates for previously visited states.
Only the independent greedy development panel measures full-policy improvement.
"""

import json
from collections import Counter
from hashlib import sha256

import numpy as np

from loom_cache import SHARDS
from loom_data import paired_weights
from loom_reward import Loom
from loom_trial import ROOT
from loom_views import files
from prism_cache import files as logs
from prism_collect import ROOT as SOURCE
from prism_forks import BINARY, audit, schedule
from v9_collect import digest, read
from v9_data import decode

EXTRA = ((21, 27), (27, 33), (33, 39))


def votes(grid, outputs):
    board = paired_weights(grid)
    _, n, _ = grid.shape
    if not all(len(z) == n and np.isfinite(z).all() for z in outputs.values()):
        raise ValueError("bad menu")
    counts = Counter(menus=1, pairs=n * (n - 1) // 2)
    for l, kind in enumerate(["win", "rule"]):
        i, j = np.nonzero(board[l])
        counts[kind + "_pairs"] += len(i)
        best = grid[:, :, l].mean(axis=0)
        for label, z in outputs.items():
            z = np.asarray(z)
            counts[kind + "_right_" + label] += int(
                (board[l, i, j] * (z[i] - z[j]) > 0).sum()
            )
            counts[kind + "_selected_" + label] += float(best[z.argmax()])
    for label, z in outputs.items():
        counts["changed_" + label] += int(np.argmax(z) != np.argmax(outputs["parent"]))
    return counts


def audit_split(nets, shards):
    from v8_fork_replay import predict

    fingerprint = sha256()
    rows = []
    for a, b in shards:
        folder = SOURCE / "continuations" / f"{a}-{b - 1}"
        if json.loads((folder / "summary.json").read_text())["program"] != digest(
            BINARY
        ):
            raise ValueError("wrong source")
        for key, i in schedule(range(a, b)).items():
            role, seed = key.split("-")
            s = int(seed)
            audit(role, s, i, folder)
            source = folder / (key + ".gz")
            fingerprint.update(bytes.fromhex(digest(source)))
            children = read(source)[1:]
            r = next(r for r in decode(logs(role, s)[1][1]) if r["index"] == i)
            rule = Loom(role)
            r["board"] = np.array([rule.terms(g)[:2] for g in children]).reshape(
                2, r["n_classes"], 2
            )
            rows.append(r)
    predict(nets, rows)
    counts = Counter()
    for r in rows:
        counts.update(votes(r["board"], {k: r[k + "_p"] for k in nets}))
    return {"counts": counts, "inputs": fingerprint.hexdigest()}


def run(extra=EXTRA, destination=ROOT / "ranking.json"):
    import torch

    from v8_model import read_policy

    torch.set_num_threads(2)
    paths = files()
    nets = {k: read_policy(p)[0].eval() for k, p in paths.items()}
    d = {
        "weights": {k: digest(p) for k, p in paths.items()},
        "fit": audit_split(nets, SHARDS),
        "new_endings": audit_split(nets, extra),
    }
    destination.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
