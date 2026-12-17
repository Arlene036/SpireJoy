"""Does changing all decisions after a pick reverse its preference?

Rankings use the frozen Pulse criterion. The second evaluation has new
sampling streams, but still the same opening, legal menu and engine state.
"""

import json
from collections import Counter
from itertools import combinations

import numpy as np

from match_audit import confirmation_grid, confirmations
from pulse_reward import Pulse
from switch_collect import ROOT, TRAIN, audit_prefix
from switch_fit import menu_target
from v9_collect import ROLES, read
from v9_data import load_parent, pairs
from vector_pilot import inputs

MIX = np.array([0.2, 0.8])


def observations():
    audit_prefix("train")
    audit_prefix("confirm")
    _, restored = confirmations()
    for role, start, path in inputs():
        rule = Pulse(role)
        _, _, _, old = load_parent((role, start, path), None, taste=rule)
        new_path = ROOT / "train" / path.name
        _, _, _, new = load_parent((role, start, new_path), None, taste=rule)
        runs = read(new_path)
        checked = confirmation_grid(runs, read(ROOT / "confirm" / path.name), rule)
        acts = {i: act for act, _, _, _, i in runs[0]["picks"]}
        for i, y in old.items():
            yield (
                role,
                start,
                i,
                acts[i],
                y,
                new[i],
                restored[role, start, i],
                checked[i],
            )


def best(scores):
    return np.flatnonzero(scores >= np.max(scores) - 1e-12)


def study(old, new, old_test, new_test):
    if (
        old_test.shape != new_test.shape
        or old_test.shape != (2, *old.shape[1:])
        or not np.isfinite([old_test, new_test]).all()
    ):
        raise ValueError("unpaired stream audit")
    merit, _, _ = menu_target(old, new, 0.8)
    a, b, c, d = [(y @ MIX).mean(0) for y in (old, new, old_test, new_test)]
    left, right = best(a), best(b)
    pooled = best(a + b)
    k = Counter(
        menus=1, options=len(a), disjoint=int(not np.intersect1d(left, right).size)
    )
    strong_a, strong_b = set(pairs(old, 0.8)), set(pairs(new, 0.8))
    for i, j in combinations(range(len(a)), 2):
        k["comparisons"] += 1
        if a[i] < a[j]:
            i, j = j, i
        if a[i] - a[j] <= 1e-12 or b[j] - b[i] <= 1e-12:
            continue
        strict = (i, j) in strong_a and (j, i) in strong_b
        for prefix in ["reversed", "strict"] if strict else ["reversed"]:
            k[prefix] += 1
            diff = (c[i] - c[j], d[j] - d[i])
            if min(diff) > 1e-12:
                k[prefix + "_both_confirm"] += 1
            elif min(diff) < -1e-12:
                k[prefix + "_contradicted"] += 1
            else:
                k[prefix + "_unclear"] += 1
    # Estimate the benefit of selecting separately for the actual successor.
    values = {
        "old_specific": c[left].mean(),
        "old_common": c[pooled].mean(),
        "new_specific": d[right].mean(),
        "new_common": d[pooled].mean(),
        "new_from_old": d[left].mean(),
        "new_shrunk": d[best(merit)].mean(),
    }
    values["specific_minus_common"] = (
        values["new_specific"]
        + values["old_specific"]
        - values["new_common"]
        - values["old_common"]
    ) / 2
    values["shrunk_minus_common"] = values["new_shrunk"] - values["new_common"]
    return k, values


def budgets(old, new, old_test, new_test):
    """Enumerate subsets of the four discovery streams. Never vary the holdout."""
    visible = (old @ MIX + new @ MIX) / 2
    unseen = ((old_test @ MIX + new_test @ MIX) / 2).mean(0)
    out = {"uniform": float(unseen.mean())}
    for n in range(1, 5):
        values = []
        for idx in combinations(range(4), n):
            winners = best(visible[list(idx)].mean(0))
            values.append(unseen[winners].mean())
        out[f"common_{n}"] = float(np.mean(values))
    out["four_minus_one"] = out["common_4"] - out["common_1"]
    out["four_minus_uniform"] = out["common_4"] - out["uniform"]
    return out


def summarize(rows):
    k = Counter()
    values = {}
    for _, start, _, _, *data in rows:
        counts, z = study(*data)
        z.update(budgets(*data))
        k.update(counts)
        values.setdefault(start, []).append(z)
    names = list(z)
    totals = np.array(
        [[sum(item[v] for item in x) for v in names] for x in values.values()]
    )
    ns = np.array([len(x) for x in values.values()])
    idx = np.random.default_rng(96845).integers(len(values), size=(5000, len(values)))
    boot = totals[idx].sum(1) / ns[idx].sum(1, keepdims=True)
    return {
        "counts": dict(k),
        "opening_clusters": len(values),
        "held": {
            v: {
                "mean": float(totals[:, i].sum() / ns.sum()),
                "interval": np.quantile(boot[:, i], [0.025, 0.975]).tolist(),
            }
            for i, v in enumerate(names)
        },
    }


def run():
    data = list(observations())
    if {s for _, s, *_ in data} != set(TRAIN):
        raise ValueError("missing opening")
    out = {"pooled": summarize(data)}
    for role in ROLES:
        out[role] = summarize([r for r in data if r[0] == role])
    for act in {r[3] for r in data}:
        out[f"act_{act}"] = summarize([r for r in data if r[3] == act])
    print(out["pooled"], flush=True)
    (ROOT / "audit.json").write_text(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
