"""Post-fit only. Compare draft projections on the exact same legal actions."""

import json
from collections import Counter

import numpy as np

from pulse_report import strata
from replica_probe import BLOCKS, contrast, metric, predict, records
from soft_fit import ROOT, SCALE, SOURCE, STARTS, SWEEP, validated
from soft_trial import ARMS
from v8_collect import BASE
from v9_collect import PARENT, ROLES, digest, read, weights
from v9_data import decode
from vector_report import matched

FILES = {
    "parent": weights(PARENT)[0],
    "instinct": BASE,
    "binary": ROOT / "soft_win" / "draft.e2ew",
    "rules": ROOT / "soft_pulse" / "draft.e2ew",
    "cold_win": ROOT / "cold_win" / "draft.e2ew",
    "cold_pulse": ROOT / "cold_pulse" / "draft.e2ew",
}


def probabilities(z):
    delta = z.astype(np.float64) - z.max()
    p = np.exp(delta)
    return p / p.sum()


def training_menus(path, role, scale):
    """Natural choices only. Measure how often the original policy would rarely take them."""
    stats = Counter()
    distinct = set()
    outcomes = Counter()
    for s in STARTS:
        file = path / f"{role}-{s}.gz"
        g, *forks = read(file)
        idx = {
            r["index"]: r
            for r in decode(file.with_suffix(".bin"))
            if r["index"] < g["end"] and r["dtype"] == 10
        }
        if set(idx) != {i for _, _, _, _, i in g["picks"]}:
            raise ValueError("missing reward menu")
        stats["wins"] += int(g["won"])
        stats["starts"] += 1
        stats["forced"] += len(forks)
        stats["forced_wins"] += sum(int(f["won"]) for f in forks)
        for _, _, opts, a, i in g["picks"]:
            r = idx[i]
            if len(opts) != r["n_classes"] or r["a"] != a:
                raise ValueError("action mismatch")
            kind, token = opts[a]
            if kind == 17:
                distinct.add(token)
            if len(opts) < 2:
                continue
            current = probabilities(r["logits"])
            base = probabilities(r["logits"] * scale)
            if current.argmax() != base.argmax():
                raise ValueError("invalid temperature")
            stats["menus"] += 1
            stats["rare"] += int(base[a] < 0.01)
            stats["not_top"] += int(a != base.argmax())
            stats["skip"] += int(kind == 18)
            stats["p99"] += int(current.max() >= 0.99)
            for temp in [1, 2, 4, 6, 8, 12, 16]:
                p = probabilities(r["logits"].astype(np.float64) * (scale / temp))
                outcomes[f"all_above_1pct_T{temp}"] += int(p.min() > 0.01)
            stats["mean_top"] += float(current.max())
            stats["entropy"] += float(
                -(current * np.log(current)).sum() / np.log(len(opts))
            )
    for key in ("mean_top", "entropy"):
        stats[key] /= stats["menus"]
    return {**stats, **outcomes, "distinct": len(distinct)}


def same_state(role, rows, nets):
    stats = strata(role, rows, nets)
    report = {}
    for arm in FILES:
        for ref in ("parent", "binary", "cold_pulse"):
            if arm == ref:
                continue
            deltas = Counter()
            for r in rows:
                old = r[ref]
                new = r[arm]
                prob = r[ref + "_p"]
                deltas["changed"] += int(old != new)
                deltas["p99"] += int(prob[old] >= 0.99)
                deltas["changed_from_p99"] += int(old != new and prob[old] >= 0.99)
                deltas["selected_rare"] += int(prob[new] < 0.01)
            report[f"{arm}_vs_{ref}"] = dict(deltas)
    return {"rates": stats, "movement": report}


def one_pick(items):
    result = {}
    for role in (*ROLES, "pooled"):
        sub = [x for x in items if role == "pooled" or x[0] == role]
        scores = {}
        for arm in FILES:
            totals = Counter()
            for _, _, y, z in sub:
                totals.update(metric(y, z[arm], 0.8))
            scores[arm] = dict(totals)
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
    items = []
    for i in range(len(BLOCKS)):
        path = ROOT / f"answers{i}.json"
        if not path.exists():
            predict(i, FILES, answer_root=ROOT)
        probe["inputs"].append(digest(path))
        items.extend(records(i, FILES, answer_root=ROOT))
    if (
        len(items) != 87
        or sum(int(np.prod(y.shape[:2])) for _, _, y, _ in items) != 1396
    ):
        raise ValueError("unpaired fork audit")
    probe["branch"] = one_pick(items)
    probe["same"] = matched(policies=FILES, projection=lambda f: f, observe=same_state)
    probe["training_menus"] = {
        r: {
            "cold": training_menus(SWEEP, r, 1),
            "soft": training_menus(SOURCE, r, SCALE),
        }
        for r in ROLES
    }
    (ROOT / "probe.json").write_text(json.dumps(probe, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
