"""Independent diagnostic forks. Never imported by training or by the actor."""

import json
from collections import Counter

import numpy as np

from delta_collect import FRESH, ROOT, actors, verify
from delta_data import advantage, returns
from delta_fit import diagnostics
from delta_trial import POLICIES, weights
from duet_reward import Duet
from horizon_reward import bonus, engine, split
from v9_collect import ROLES, digest, read
from v9_data import load_parent


def grids(role, seed):
    path = ROOT / "train" / f"{role}-{seed}.gz"
    rule = Duet(role)
    _, rows, _, slots = load_parent((role, seed, path), None, taste=rule.base)
    games = read(path)
    boards = {i: np.full((*tab.shape[:2], 5), np.nan) for i, tab in slots.items()}
    for g in games[1:]:
        i, _, rep, a, _n = g["fork"]
        w, p = slots[i][rep, a]
        j = rule.target(g)
        h = bonus(True, j, [engine(b) for b in split(g)[0]]) if w else 0.0
        boards[i][rep, a] = w, p, j, h, float(p >= rule.base.reference["cut"])
    for i, board in boards.items():
        if not np.isfinite(board).all() or board.shape[0] != 4:
            raise ValueError("incomplete diagnostic menu")
        yield rows[i], board


def mix(v):
    """Uniform over the maximizing set, including all-loss and tied roots."""
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError("invalid choice vector")
    w = (v >= v.max() - 1e-12).astype(float)
    return w / w.sum()


def out_of_stream(board):
    """How well would a 3-stream fork predict a fourth policy stream?"""
    if board.shape[0] != 4 or board.shape[2] != 5 or not np.isfinite(board).all():
        raise ValueError("bad audit")
    values = {
        "win": board[:, :, 0],
        "horizon": 0.2 * board[:, :, 0] + 0.8 * board[:, :, 3],
        "delta": returns(board[:, :, :3], False),
    }
    # Outcomes chosen before examining the fourth stream.
    y = np.stack((values["win"], values["delta"], board[:, :, 4]), axis=-1)
    result = {}
    for k, q in values.items():
        shifts = []
        for rep in range(4):
            p = mix(np.delete(q, rep, axis=0).mean(0))
            shifts.append((p - 1.0 / len(p)) @ y[rep])
        result[k] = np.mean(shifts, axis=0)
    return result


def mean_delta(xs):
    w, r, h = np.mean(xs, axis=0)
    return {"win": float(w), "reward": float(r), "high": float(h)}


def actor_audit(rows, boards, nets):
    import torch

    from v8_model import pack

    z = {k: [] for k in nets}
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            part = rows[i : i + 16]
            batch = pack(part)
            for tag, net in nets.items():
                b = net.policy(batch)
                for r, zs in zip(part, b, strict=True):
                    v = zs[: r["n_classes"]].double().numpy()
                    if not np.isfinite(v).all() or (
                        tag == "parent" and not np.allclose(v, r["logits"], atol=0.003)
                    ):
                        raise ValueError("unmatched root")
                    z[tag].append(v)
    selection = {}
    y = [
        np.column_stack(
            (
                g[:, :, 0].mean(0),
                returns(g[:, :, :3], False).mean(0),
                g[:, :, 4].mean(0),
            )
        )
        for g in boards
    ]
    for tag, values in z.items():
        choices = [v.argmax() for v in values]
        selection[tag] = {
            "gain_vs_uniform": mean_delta(
                [q[a] - q.mean(0) for q, a in zip(y, choices, strict=True)]
            ),
            "changed_vs_joint": sum(
                int(a != v.argmax()) for a, v in zip(choices, z["joint"], strict=True)
            ),
        }
    # The only difference between these two policies is the draft projection.
    # Remove its fixed gain to recover predicted changes in reward units.
    gamma = json.loads((ROOT / "delta/summary.json").read_text())["guard"]["gain"]
    v = [
        (a - b - (a - b).mean()) / gamma
        for a, b in zip(z["delta"], z["joint"], strict=True)
    ]
    target = [advantage(g[:, :, :3], False) for g in boards]
    return selection, diagnostics(v, target)


def moments(q):
    """Same-root centering, then compare dot products *across* random streams."""
    if q.ndim != 2 or min(q.shape) < 2 or not np.isfinite(q).all():
        raise ValueError("need multiple actions and policy streams")
    d = q - q.mean(1, keepdims=True)
    total = np.mean(d * d)
    cross = np.mean(d * (d.sum(0) - d)) / (len(d) - 1)
    return np.array([total, cross])


def consistency(groups, boards):
    """Equal menu weights. Resample opening IDs, preserving every child."""
    groups = np.array(groups)
    keys = np.unique(groups)
    if len(keys) < 2 or len(groups) != len(boards):
        raise ValueError("need independent openings")
    rng = np.random.default_rng(96896)
    indices = rng.integers(len(keys), size=(5000, len(keys)))
    y = {
        "win": [g[:, :, 0] for g in boards],
        "delta": [returns(g[:, :, :3], False) for g in boards],
        "high": [g[:, :, 4] for g in boards],
    }
    out = {}
    for tag, items in y.items():
        stats = np.stack([moments(x) for x in items])
        total, cross = stats.mean(0)
        pooled = np.stack([stats[groups == k].sum(0) for k in keys])
        t, c = pooled[indices].sum(1).T
        ok = t > 0
        out[tag] = {
            "variance": float(total),
            "cross_moment": float(cross),
            "ratio": float(cross / total) if total else None,
            "interval": np.quantile(c[ok] / t[ok], [0.025, 0.975]).tolist()
            if ok.any()
            else None,
            "valid": int(ok.sum()),
        }
    return out


def audit():
    import torch

    from v8_model import read_policy

    torch.set_num_threads(2)
    verify()
    files = {k: weights(k)[-1] for k in POLICIES}
    files["parent"] = actors()[-1]
    nets = {k: read_policy(path)[0].eval() for k, path in files.items()}
    out = {
        "openings_per_role": len(FRESH),
        "weights": {k: digest(p) for k, p in files.items()},
        "roles": {},
    }
    for role in ROLES:
        stats = Counter()
        rows = []
        boards = []
        groups = []
        for seed in FRESH:
            for row, g in grids(role, seed):
                stats.update(menus=1, options=g.shape[1], branches=4 * g.shape[1])
                if g.shape[1] < 2:
                    continue
                groups.append(seed)
                rows.append(row)
                boards.append(g)
                stats.update(
                    all_win=int(g[:, :, 0].all()), none_win=int(not g[:, :, 0].any())
                )
        scores = [out_of_stream(g) for g in boards]
        choices, diag = actor_audit(rows, boards, nets)
        out["roles"][role] = {
            "counts": stats,
            "consistency": consistency(groups, boards),
            "policy_effects": choices,
            "regression": diag,
            "stream_test": {k: mean_delta([s[k] for s in scores]) for k in scores[0]},
        }
    return out


if __name__ == "__main__":
    (ROOT / "audit.json").write_text(
        json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    )
