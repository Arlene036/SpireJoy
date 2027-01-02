"""Offline signal audit. No tuning or new rollouts use these comparisons."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g134_target import backup, target


def split_test(q, p, scale):
    """Use the same two-stream selector to score its own and unseen outcomes."""
    out = backup(q, p, scale, True)
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    base = q @ (p / p.sum())
    fitted = np.concatenate(
        [v @ target(v.repeat(2, axis=0), p, scale) for v in (q[:2], q[2:])]
    )
    return float((fitted - base).mean()), float((out - base).mean())


def audit(row, scale):
    d = row["dist"]
    p = d["guard"]
    q = row["q"]
    y = row["small"].double().numpy()
    y /= y.sum()
    fit, other = split_test(q, p, scale)
    value = q.mean(0)
    delta = d["first"] - p
    rare = p < 0.001
    return {
        "selector_fit": fit,
        "selector_other": other,
        "target_fit": float(value @ (y - p)),
        "first_guard": float(value @ delta),
        "focus_guard": float(value @ (d["focus"] - p)),
        "first_raw_guard_raw": float(value @ (d["first0"] - d["guard0"])),
        "target_tv": float(0.5 * np.abs(y - p).sum()),
        "actual_tv": float(0.5 * np.abs(delta).sum()),
        "rare_target_gain": float(np.maximum(0, y - p)[rare].sum()),
        "rare_actual_gain": float(np.maximum(0, delta)[rare].sum()),
    }


def assess(roots, scales):
    from g134_diagnostics import aggregate

    pooled = defaultdict(list)
    for r in roots:
        _, h, s = r["job"]
        pooled[h + "/draft"].append((s, audit(r["draft"], scales[h + "/draft"])))
        for b in r["branches"]:
            if b["reachable"]:
                row = b["menus"][-1]
                pooled[h + "/play"].append((s, audit(row, scales[h + "/combat"])))
    return {k: aggregate(rows) for k, rows in pooled.items()}


def report():
    import torch

    import g135_diagnostics as diag
    import g135_play as play
    import g135_train as train
    from v8_collect import digest

    torch.set_num_threads(1)
    inputs = json.loads(train.OUT.read_text())
    reference = Path("results/graph135-diagnostics.json")
    if inputs["inputs"] != train.origin():
        raise ValueError("different training snapshot")
    actors = {k: play.stamp(k) for k in play.NAMES}
    if actors != json.loads(reference.read_text())["actors"]:
        raise ValueError("different inference settings")
    nets = {
        k: train.read_net(play.folder(play.ARMS[k])).requires_grad_(False)
        for k in play.NAMES
    }
    result = {"inputs": {str(p): digest(p) for p in (reference, train.OUT)}}
    for part in ("train", "hold"):
        roots, _ = train.load(part, nets["guard"])
        train.label(roots, inputs["scale"])
        diag.predict(nets, roots)
        result[part] = assess(roots, inputs["scale"])
        del roots
    result["supply"] = training_supply()
    return result


def win_signal(values):
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] != 4 or x.shape[1] < 2 or x.shape[2] != 9:
        raise ValueError("unexpected rollout")
    w = x[:, :, 6]
    if not np.isin(w, [0, 1]).all():
        raise ValueError("missing terminal status")
    q = x[:, :, 3:6] @ np.array([0.30, 0.40, 0.30])
    return {
        "menus": 1,
        "rollouts": w.size,
        "wins": int(w.sum()),
        "any_win": int(w.any()),
        "separable_win": int(np.ptp(w.mean(0)) > 0),
        "separable_progress": int(np.ptp(x[:, :, 7].mean(0)) > 0),
        "separable_q": int(np.ptp(q.mean(0)) > 1e-8),
    }


def training_supply():
    """One count per menu. The original replay check is not a training draw."""
    from collections import Counter

    import g135_bank as bank

    by_key = defaultdict(Counter)
    for j in bank.jobs():
        split, h, _ = j
        if split != "train":
            continue
        draft = bank.read(bank.prior.path(j))["menus"]["draft"]
        by_key[h + "/draft"].update(win_signal(draft["values"]))
        for b in bank.read(bank.path(j))["branches"]:
            for i, row in enumerate(b["menus"]):
                counts = win_signal(row["values"])
                by_key[h + "/distinct"].update(counts)
                if i == 0:
                    by_key[h + "/random"].update(counts)
                if i == len(b["menus"]) - 1:
                    by_key[h + "/first"].update(counts)
    return by_key
