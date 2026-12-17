"""Paired screens and single-pick transfer. Executed only after fitting."""

import json
from collections import Counter

import numpy as np

from pulse_report import strata
from replica_probe import BLOCKS, contrast, metric, predict, records
from soft_fit import actor_files
from switch_collect import ALT, ROOT
from switch_fit import ARMS, validated
from v8_collect import BASE
from v9_collect import PARENT, ROLES, digest, weights
from vector_report import matched

FILES = {
    "parent": weights(PARENT)[0],
    "instinct": BASE,
    "start": actor_files(ALT)[2],
    "binary": actor_files(ROOT / "win")[2],
    "pulse": actor_files(ROOT / "pulse")[2],
    "rules": actor_files(ROOT / "relay")[2],
}


def same_state(role, rows, nets):
    rates = strata(role, rows, nets)
    changes = {}
    for ref in ("instinct", "start", "binary", "pulse"):
        totals = Counter()
        for r in rows:
            a, b = r["rules"], r[ref]
            p = r[ref + "_p"]
            totals["changed"] += int(a != b)
            totals["selected_rare"] += int(p[a] < 0.01)
            totals["p99"] += int(p[b] >= 0.99)
            totals["changed_from_p99"] += int(a != b and p[b] >= 0.99)
            totals["mean_tv"] += float(
                np.abs(np.subtract(p, r["rules_p"])).sum() / 2
            ) / len(rows)
        changes[ref] = dict(totals)
    return {"rates": rates, "relay_vs": changes}


def branches(items):
    if len(items) != 87 or sum(y.shape[0] * y.shape[1] for _, _, y, _ in items) != 1396:
        raise ValueError("unpaired branch audit")
    result = {}
    for role in (*ROLES, "pooled"):
        sub = [x for x in items if role == "pooled" or x[0] == role]
        scores = {arm: Counter() for arm in FILES}
        for _, _, y, z in sub:
            for arm in FILES:
                scores[arm].update(metric(y, z[arm], 0.8))
        result[role] = {
            "scores": scores,
            "vs": {
                arm: contrast(sub, "rules", arm, 0.8) for arm in FILES if arm != "rules"
            },
        }
    return result


def run():
    for k in ARMS:
        validated(k)
    probe = {"actors": {k: digest(p) for k, p in FILES.items()}, "inputs": []}
    for i in range(len(BLOCKS)):
        path = ROOT / f"answers{i}.json"
        if not path.exists():
            predict(i, FILES, answer_root=ROOT)
        probe["inputs"].append(digest(path))
    items = [x for i in range(len(BLOCKS)) for x in records(i, FILES, answer_root=ROOT)]
    probe["branch"] = branches(items)
    probe["same"] = matched(policies=FILES, projection=lambda f: f, observe=same_state)
    (ROOT / "probe.json").write_text(json.dumps(probe, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
