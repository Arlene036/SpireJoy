"""Evaluate the probability assigned to tried alternatives. Never used to fit."""

from collections import Counter
from statistics import median

import numpy as np

from pulse_fit import ARMS, STARTS, SWEEP
from pulse_fit import ROOT as RANDOM
from pulse_reward import Pulse
from pulse_schedule import ROOT, SELECTED, planned_roots
from v9_collect import read, weights
from v9_data import decode


def ranks(records):
    """A low-prior action can win, yet still fail to become the preferred action."""
    counts = Counter()
    gaps = []
    changes = []
    for row in records:
        old = row["logits"].astype(float)
        p = np.exp(old - old.max())
        p /= p.sum()
        for idx, score in enumerate(row["scores"]):
            if p[idx] >= 0.001:
                continue
            counts["rare"] += 1
            if score <= 0:
                continue
            counts["won"] += 1
            if score <= max(row["scores"][:idx] + row["scores"][idx + 1 :], default=0):
                continue
            counts["best"] += 1
            counts["now_first"] += int(idx == row["new"])
            counts["higher"] += int(row["new_p"][idx] > p[idx])
            gaps.append(float(old.max() - old[idx]))
            changes.append(float(np.log(max(1e-100, row["new_p"][idx]) / p[idx])))
    return {
        "counts": dict(counts),
        "median_initial_logit_gap": median(gaps) if gaps else None,
        "median_log_probability_change": median(changes) if changes else None,
    }


def menu_rows(role, src):
    rule = Pulse(role)
    rows = []
    for s in STARTS:
        f = src / f"{role}-{s}.gz"
        g, *branches = read(f)
        root = branches[0]["fork"][0]
        options = next(o for *_, o, _, i in g["picks"] if i == root)
        ordered = sorted(branches, key=lambda b: b["fork"][3])
        if any(b["fork"][0] != root for b in ordered) or [
            b["fork"][3] for b in ordered
        ] != list(range(len(options))):
            raise ValueError("incomplete options")
        r = next(d for d in decode(f.with_suffix(".bin")) if d["index"] == root)
        if list(r["cls_kind"]) != [item[0] for item in options]:
            raise ValueError("menu changed")
        scores = [0.2 * int(b["won"]) + 0.8 * rule.target(b) for b in ordered]
        rows.append(dict(r, scores=scores))
    return rows


def diagnostics(role, by_act):
    from v8_fork_replay import predict
    from v8_model import read_policy

    metrics = {}
    for label, folder, src in [
        ("random", RANDOM, SWEEP),
        ("scheduled", ROOT, SELECTED),
    ]:
        rows = menu_rows(role, src)
        metrics[label] = {}
        for arm in ARMS:
            net = read_policy(weights(folder / arm)[0])[0].eval()
            predict({"new": net}, rows)
            metrics[label][arm] = ranks(rows)
    types = set()
    acts = Counter()
    overlaps = 0
    for s in STARTS:
        key = f"{role}-{s}"
        game, *branches = read(SWEEP / f"{key}.gz")
        index = by_act[key]
        act, _, o, _, _ = next(p for p in game["picks"] if p[-1] == index)
        types.update(t for kind, t in o if kind == 17)
        acts[str(act)] += 1
        if read(SELECTED / f"{key}.gz")[1]["fork"][0] == branches[0]["fork"][0]:
            overlaps += 1
    metrics["same_root_count"] = overlaps
    metrics["same_act_proposal"] = {"distinct": len(types), "acts": dict(acts)}
    return metrics


def add_diagnostics(report):
    by_act = planned_roots(match_act=True)
    for role, r in report["roles"].items():
        r["diagnostics"] = diagnostics(role, by_act)
        r["single_trial_audit"] = repeat_audit(role)


def generalizes(grid, logits):
    """Rotate discovery and confirmation within an option-complete 4x grid."""
    if grid.shape != (4, len(logits)) or not np.isfinite(grid).all():
        raise ValueError("repeat grid not complete")
    prior = np.exp(logits.astype(float) - max(logits))
    favorite = int(prior.argmax())
    result = []
    for split, trial in enumerate(grid):
        top = int(trial.argmax())
        if (trial == trial[top]).sum() != 1 or prior[top] >= 0.001 * prior.sum():
            continue
        confirm = np.delete(grid, split, axis=0).mean(0)
        result.append(
            (
                float(trial[top] - trial[favorite]),
                float(confirm[top] - confirm[favorite]),
                int(confirm[top] > np.delete(confirm, top).max()),
            )
        )
    return result


def repeat_audit(role):
    from vector_pilot import inputs

    tests = []
    grids = 0
    rule = Pulse(role)
    for k, _, f in inputs():
        if k != role:
            continue
        rows = {
            r["index"]: r for r in decode(f.with_suffix(".bin")) if r["dtype"] == 10
        }
        batch = {}
        _, *branches = read(f)
        for b in branches:
            root, _, repeat, a, n = b["fork"]
            batch.setdefault(root, np.full((4, n), np.nan))[repeat, a] = 0.2 * b[
                "won"
            ] + 0.8 * rule.target(b)
        for root, h in batch.items():
            grids += 1
            tests.extend(generalizes(h, rows[root]["logits"]))
    return {
        "menus": grids,
        "splits": len(tests),
        "better": sum(b > 0 for _, b, _ in tests),
        "tied": sum(b == 0 for _, b, _ in tests),
        "best": sum(c for _, _, c in tests),
        "discovery_gap": float(np.mean([a for a, _, _ in tests])) if tests else None,
        "confirmation_gap": float(np.mean([b for _, b, _ in tests])) if tests else None,
    }
