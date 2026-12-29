"""Why would the new loss make the actor skip? Decompose the initial logit gradient.

Only first presentations, no reuse. PPO, clipping, Adam and other menus can change
the actual parameter update, which is evaluated separately on held-out menus.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g26_eval import encode
from g84_play import PRE, STEPS, home
from g84_policy import target
from v8_collect import digest


def contribution(r):
    n = r["options"]
    values = np.asarray(r["values"]).reshape(4, n, 6)
    branches = [
        {"streams": [{"joy": float(v[1]), "won": float(v[0])} for v in option]}
        for option in values.transpose(1, 0, 2)
    ]
    q = target(branches)
    if q is None:
        return None, None
    if sorted(r["kinds"]) != [17] * (n - 1) + [18]:
        return True, None
    i = r["kinds"].index(18)
    z = np.asarray(r["scores"], float)
    p = np.exp(z - z.max())
    # Only non-card logits preserve their softmax probability through projection.
    prob = p[i] / p.sum()
    v = q[i].item()
    return True, [float(prob), 1 / n, v, 1 / n - prob, v - 1 / n, v - prob]


def analyze(k):
    path = home(k) / "train.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    groups = defaultdict(list)
    if len(rows) != STEPS:
        raise ValueError("training incomplete")
    for r in rows[PRE:]:
        used = 0
        for item in r["outcomes"]:
            active, y = contribution(item)
            used += int(bool(active))
            if y is not None:
                for g in (
                    "all",
                    item["phase"],
                    "early_half" if r["step"] <= 96 else "later_half",
                    item["hero"],
                ):
                    groups[g].append(y)
        if r["replay"]["new"] != used:
            raise ValueError("failed to reconstruct targets")
    names = ("old", "flat", "target", "flattening", "returns", "total")
    out = {}
    for g, items in groups.items():
        means = np.mean(items, axis=0)
        if not np.isclose(means[3] + means[4], means[5]):
            raise ValueError("gradient identity")
        out[g] = {"n": len(items), **dict(zip(names, means.tolist(), strict=True))}
    return {"history": digest(path), "groups": out}


if __name__ == "__main__":
    report = {
        "code": digest(Path(__file__)),
        **{k: analyze(k) for k in ("full", "bare")},
    }
    Path("results/graph84-pressure.json").write_text(encode(report) + "\n")
