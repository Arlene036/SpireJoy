"""Cross-check rare-action evidence across disjoint simulator streams.

A stream shared between two continuation policies stays on the same side of
the split. Evaluate a hypothetical fork target, without fitting any new network.
"""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

import g131_fork as late
from g26_eval import encode
from g65_panel import paired
from g129_objective import distribution
from v8_collect import digest


def probe(p, outcomes, scale):
    p = np.array(p, dtype=float)
    p /= p.sum()
    rare = p < 0.001
    if outcomes.shape != (2, 4, len(p)):
        raise ValueError("require both policies on four paired streams")
    if not np.isfinite(outcomes).all() or (p < 0).any():
        raise ValueError("bad sample")
    diffs = []
    for fit in combinations(range(4), 2):
        test = sorted(set(range(4)) - set(fit))
        # Each of the two consistency halves contains both policies on one seed.
        train = outcomes[:, fit, :].transpose(1, 0, 2).reshape(4, len(p))
        observed = outcomes[:, test, :].mean((0, 1))
        baseline = p @ observed
        y = distribution(train, p, scale)[1]
        limited = np.clip(y, p / 3, p * 3)
        limited /= limited.sum()
        added = np.maximum(y - p, 0) * rare
        row = {
            "rare_gain": float(added @ (observed - baseline)),
            "rare_added": float(added.sum()),
            "rare_supported": int(added.sum() > 0.01),
            "rare_fit_gain": float(added @ (train.mean(0) - p @ train.mean(0))),
            "held_delta": float((y - limited) @ observed),
            "fit_delta": float((y - limited) @ train.mean(0)),
        }
        for name, weights in (("original", y), ("limited", limited)):
            row[name + "_fit"] = float((weights - p) @ train.mean(0))
            row[name + "_held"] = float((weights - p) @ observed)
        diffs.append(row)
    return {k: np.mean([r[k] for r in diffs]) for k in diffs[0]}


def main():
    result = Path("results/graph133-training.json")
    scales = json.loads(result.read_text())["groups"]
    doc = {
        "dependencies": {
            str(k): digest(Path(k))
            for k in (
                result,
                "g133_transfer.py",
                "g129_objective.py",
                "g131_fork.py",
                "g65_panel.py",
                late.mark("hold"),
            )
        }
    }
    groups = defaultdict(dict)
    for r in late.records("hold"):
        if r["tag"] != "combat":
            continue
        h = r["hero"]
        s = r["opening"]
        if s in groups[h]:
            raise ValueError("duplicate opening")
        u = r["values"]
        q = u[..., 3:6] @ np.array([0.30, 0.40, 0.30])
        groups[h][s] = probe(r["prob"], q, scales[h + "/combat"]["late"][1])
    for h, group in groups.items():
        metrics = {
            key: paired([r[key] for r in group.values()])
            for key in next(iter(group.values()))
        }
        doc[h] = {"openings": len(group), "metrics": metrics}
        print(h, len(group), metrics, flush=True)
    Path("results/graph133-transfer.json").write_text(encode(doc) + "\n")


if __name__ == "__main__":
    main()
