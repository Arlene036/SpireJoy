"""Compare legal actions on identical public inputs under fixed continuations."""

import json
from collections import Counter

import numpy as np

from balance_fit import ROOT, validate
from pulse_fit import ARMS
from pulse_report import strata
from pulse_schedule import ROOT as COVER
from replica_probe import BLOCKS, POLICIES, contrast, metric, predict, records
from v9_collect import PARENT, ROLES, digest, weights
from vector_report import matched

FOLDERS = {
    "parent": PARENT,
    "cover_win": COVER / "win",
    "cover": COVER / "pulse",
    "binary": ROOT / "win",
    "rules": ROOT / "pulse",
}
ACTORS = {
    "instinct": POLICIES["instinct"],
    **{k: weights(v)[0] for k, v in FOLDERS.items()},
}


def behavior(role, rows, nets):
    counts = strata(role, rows, nets)
    changes = {}
    for key in ("parent", "binary", "cover"):
        switched = [r for r in rows if r[key] != r["rules"]]
        changes[key] = {
            "changed": len(switched),
            "changed_from_p99": sum(
                int(r[key + "_p"][r[key]] >= 0.99) for r in switched
            ),
            "p99": sum(int(r[key + "_p"][r[key]] >= 0.99) for r in rows),
            "menus": len(rows),
        }
    return {"rates": counts, "vs": changes}


def summarize(items):
    output = {}
    for role in [*ROLES, "pooled"]:
        group = [x for x in items if role == "pooled" or x[0] == role]
        scores = {}
        for arm in ACTORS:
            totals = Counter()
            for _, _, y, z in group:
                totals.update(metric(y, z[arm], 0.8))
            scores[arm] = dict(totals)
        output[role] = {
            "scores": scores,
            "vs": {
                arm: contrast(group, "rules", arm, 0.8)
                for arm in ACTORS
                if arm != "rules"
            },
        }
    return output


def run():
    for arm in ARMS:
        validate(arm)
    trial = []
    sources = []
    for i in range(len(BLOCKS)):
        path = ROOT / f"answers{i}.json"
        if not path.exists():
            predict(i, ACTORS, answer_root=ROOT)
        sources.append(digest(path))
        trial.extend(records(i, ACTORS, answer_root=ROOT))
    if len(trial) != 87 or sum(np.prod(y.shape[:2]) for _, _, y, _ in trial) != 1396:
        raise ValueError("missing fixed continuations")
    return {
        "inputs": sources,
        "actors": {k: digest(p) for k, p in ACTORS.items()},
        "fixed": matched(policies=FOLDERS, observe=behavior),
        "reused": summarize(trial),
    }


if __name__ == "__main__":
    (ROOT / "probe.json").write_text(json.dumps(run(), indent=2, allow_nan=False))
