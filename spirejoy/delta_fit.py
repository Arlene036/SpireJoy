"""Predict centered differences in terminal returns and fold them into the draft head."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from delta_collect import ROOT
from delta_data import advantage, training
from delta_joint import checkpoint, config, load
from soft_fit import actor_files
from switch_fit import restore
from v9_collect import digest

LABELS = ("binary", "delta", "joint")
TRUST = 0.10
TEMPERATURE = 0.035
SHRINK = 1 / 32


def center(x):
    return x - x.mean(axis=0, keepdims=True)


def features(model, rows):
    """Exact input to the deployed final projection, one row per legal option."""
    import torch

    from v8_model import pack

    records = []
    captured = []
    hook = model.draft_out.register_forward_pre_hook(lambda m, x: captured.append(x[0]))
    try:
        with torch.no_grad():
            for i in range(0, len(rows), 24):
                block = rows[i : i + 24]
                if any(r["is_combat"] or r["dtype"] != 10 for r in block):
                    raise ValueError("not a draft")
                z = model(pack(block), False)[0]
                x = captured.pop()
                for r, h, b in zip(block, x, z, strict=True):
                    n = r["n_classes"]
                    if (
                        n < 1
                        or not b[:n].isfinite().all()
                        or not b[n:].isneginf().all()
                    ):
                        raise ValueError("changed legal mask")
                    records.append(
                        (center(h[:n].double().numpy()), b[:n].double().numpy())
                    )
    finally:
        hook.remove()
    return records


def ridge(xs, ys, cells):
    """Equal weight by hero and act, then by menu and legal option."""
    if not xs or len(xs) != len(ys) or len(xs) != len(cells):
        raise ValueError("unpaired credits")
    counts = Counter(cells)
    x, y = [], []
    for u, v, c in zip(xs, ys, cells, strict=True):
        if len(u) != len(v) or not len(v) or v.ndim != 1:
            raise ValueError("incomplete action label")
        scale = (len(v) * counts[c] * len(counts)) ** -0.5
        x.append(center(u) * scale)
        y.append(center(v) * scale)
    m = np.concatenate(x)
    b = np.concatenate(y)
    h = m.T @ m
    penalty = float(SHRINK * np.trace(h))
    if not np.isfinite(m).all() or not np.isfinite(b).all() or penalty <= 0:
        raise ValueError("invalid regression")
    return np.linalg.solve(h + penalty * np.eye(len(h)), m.T @ b), penalty


def diagnostics(pred, truth):
    if len(pred) != len(truth) or not pred:
        raise ValueError("need complete menus")
    u = np.concatenate(pred)
    v = np.concatenate(truth)
    return {
        "menus": len(pred),
        "rmse": float(np.sqrt(np.mean((v - u) ** 2))),
        "zero_rmse": float(np.sqrt(np.mean(v**2))),
        "alignment": float((u @ v) / max(1e-12, np.linalg.norm(u) * np.linalg.norm(v))),
        "top_gain": float(
            np.mean([x[int(z.argmax())] for x, z in zip(truth, pred, strict=True)])
        ),
    }


def solve(inputs, menus, groups, binary):
    xs = [x for x, _ in inputs]
    ys = [advantage(m[4], binary) for m in menus]
    cells = [(m[0], m[1]) for m in menus]
    if len(groups) != len(menus) or len(set(groups)) < 4:
        raise ValueError("insufficient groups")
    # Same seed across both roles stays in one fold. PPO has seen these roots,
    # so held-out here refers only to the final regression.
    folds = groups % 4
    predicted = [None] * len(ys)
    for fold in range(4):
        keep = np.where(folds != fold)[0]
        coef, _ = ridge(
            [xs[i] for i in keep], [ys[i] for i in keep], [cells[i] for i in keep]
        )
        for i in np.where(folds == fold)[0]:
            predicted[i] = xs[i] @ coef
    coef, penalty = ridge(xs, ys, cells)
    return coef, {
        "heads_only_cv": diagnostics(predicted, ys),
        "fitted": diagnostics([x @ coef for x in xs], ys),
        "penalty": penalty,
    }


def guard(records, coef):
    """Back off only for excessive displacement on unlabeled training menus."""
    if not records:
        raise ValueError("missing guard")

    def soft(z):
        x = np.exp(z - z.max())
        return x / x.sum()

    def shift(t):
        changes = []
        for h, z in records:
            q = z + t * (h @ coef)
            changes.append(
                [np.abs(soft(z) - soft(q)).sum() / 2, z.argmax() != q.argmax()]
            )
        tv, rate = np.mean(changes, axis=0)
        return {"tv": float(tv), "change_rate": float(rate), "gain": float(t)}

    lo, hi = 0.0, 1 / TEMPERATURE
    if shift(hi)["tv"] <= TRUST:
        return shift(hi)
    for _ in range(20):
        mid = (lo + hi) * 0.5
        if shift(mid)["tv"] <= TRUST:
            lo = mid
        else:
            hi = mid
    return shift(lo)


def manifest(binary):
    return {
        **config(),
        "checkpoint": digest(checkpoint(binary)),
        "projection": digest(Path(__file__)),
        "temperature": TEMPERATURE,
        "max_tv": TRUST,
        "shrink": SHRINK,
    }


def validate(tag):
    path = ROOT / tag
    data = json.loads((path / "summary.json").read_text())
    if (
        tag not in LABELS
        or data["label"] != tag
        or data["config"] != manifest(tag == "binary")
        or data["actors"] != list(map(digest, actor_files(path)))
        or len(data["updates"]) != 3
        or data["guard"]["tv"] > TRUST + 1e-6
        or (tag == "joint") != (data["guard"]["gain"] == 0)
    ):
        raise ValueError("stale model or excessive displacement")
    return data


def fit(tag, menus, guards, groups, info):
    import torch

    binary = tag == "binary"
    state = load(binary, info)
    model, _ = restore()
    model.load_state_dict(state["model"])
    model.eval()
    path = ROOT / tag
    path.mkdir(parents=True, exist_ok=True)
    n = len(menus)
    inputs = [m[3] for m in menus] + guards
    obs = features(model, inputs)
    coef, stats = solve(obs[:n], menus, groups, binary)
    shift = guard(obs[n:], coef if tag != "joint" else 0 * coef)
    if tag == "joint":
        shift["gain"] = 0.0
    with torch.no_grad():
        model.draft_out.weight.add_(
            torch.tensor(shift["gain"] * coef, dtype=model.draft_out.weight.dtype)
        )

    # Keep identical padding and batch boundaries for a bitwise hidden-state check.
    after = features(model, inputs)
    for (x, z), (a, b) in zip(obs, after, strict=True):
        if not np.array_equal(a, x) or not np.allclose(
            center(b - z), shift["gain"] * x @ coef, atol=2e-5
        ):
            raise ValueError(
                (
                    "folding changed the intended log odds",
                    np.max(abs(a - x)),
                    np.max(abs(center(b - z) - shift["gain"] * x @ coef)),
                )
            )
    files = actor_files(path)
    model.export(files[0], False, tag)
    model.export(files[1], True, tag)
    model.export(files[2], False, tag, draft=True)
    meta = {
        "label": tag,
        "training": state["info"],
        "updates": state["updates"],
        "config": manifest(binary),
        "regression": stats,
        "guard": shift,
        "actors": list(map(digest, files)),
    }
    (path / "summary.json").write_text(
        json.dumps(meta, indent=2, allow_nan=False) + "\n"
    )
    print(tag, stats, shift, flush=True)
    validate(tag)


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+", choices=LABELS)
    args = p.parse_args()
    sample, *data = training()
    del sample
    for label in args.labels:
        fit(label, *data)
