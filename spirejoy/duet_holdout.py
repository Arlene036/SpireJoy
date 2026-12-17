"""Measure ranking before/after adaptation with identical held-out continuations."""

import json
from collections import Counter

import numpy as np

from duet_probe import RAW, policies
from duet_reward import Duet, evidence
from duet_trial import ROOT
from replica_probe import BLOCKS, checked_predictions
from v9_collect import ROLES, digest, read

MEASURES = ("win", "high", "terminal", "complement")
LABELS = ("binary", "rules", *RAW)
COMPARE = (("rules", "binary"), ("rules", "pre_rules"), ("binary", "pre_binary"))


def observations(rule, branches):
    grids = {}
    for g in branches:
        i, _, stream, choice, n = g["fork"]
        y = grids.setdefault(i, np.full((4, n, len(MEASURES)), np.nan))
        if (
            y.shape[1] != n
            or not (0 <= choice < n and 0 <= stream < 4)
            or np.isfinite(y[stream, choice, 0])
        ):
            raise ValueError("duplicate or unmatched alternative")
        w = int(g["won"])
        y[stream, choice] = [
            w,
            int(w and rule.base.target(g) >= rule.base.reference["cut"]),
            0.2 * w + 0.8 * rule.target(g),
            evidence(g)[0],
        ]
    if not all(np.isfinite(y).all() for y in grids.values()):
        raise ValueError("incomplete alternatives")
    return grids


def compare(y, old, new):
    if y.shape[0] != 4 or y.shape[2] != len(MEASURES) or not np.isfinite(y).all():
        raise ValueError("invalid grid")
    d = Counter(menus=1, changed=int(new != old))
    if new == old:
        return d
    gain = y[:, new] - y[:, old]
    for k, x in zip(MEASURES, gain.T, strict=True):
        d[k + "_sum"] = float(x.sum())
        d[k + "_up"] = int(x.mean() > 1e-9)
        d[k + "_down"] = int(x.mean() < -1e-9)
    both = (y[:, new, 0] == 1) & (y[:, old, 0] == 1)
    d.update(
        shared=int(both.sum()),
        better=int((gain[both, 2] > 1e-9).sum()),
        worse=int((gain[both, 2] < -1e-9).sum()),
    )
    return d


def audit(*, root=ROOT, files=None, pairs=COMPARE):
    files = files or policies()
    labels = sorted({k for pair in pairs for k in pair})
    data = {k: {a + "_vs_" + b: Counter() for a, b in pairs} for k in ROLES}
    for block in range(len(BLOCKS)):
        tasks, logits = checked_predictions(block, files, answer_root=root)
        for k, _, p in tasks:
            _, *branches = read(p)
            grids = observations(Duet(k), branches)
            for i, y in grids.items():
                z = {key: logits[key][f"{p.stem}-{i}"] for key in labels}
                if any(
                    len(v) != y.shape[1] or not np.isfinite(v).all() for v in z.values()
                ):
                    raise ValueError("bad predictions")
                for a, b in pairs:
                    data[k][a + "_vs_" + b].update(
                        compare(y, np.argmax(z[b]), np.argmax(z[a]))
                    )
    probe = json.loads((root / "probe.json").read_text())
    if probe["actors"] != {k: digest(v) for k, v in files.items()}:
        raise ValueError("changed policy")
    for k, arms in data.items():
        ref = probe["test"][k]
        for key, d in arms.items():
            if d["menus"] != ref["n"] or d["changed"] != ref["contrast"][key][
                "counts"
            ].get("changed", 0):
                raise ValueError("different menu decisions")
    return {"probe": digest(root / "probe.json"), "roles": data}


if __name__ == "__main__":
    (ROOT / "holdout.json").write_text(
        json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    )
