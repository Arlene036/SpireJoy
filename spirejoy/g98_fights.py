"""Unassisted generalization on fixed, held-out battle menus with paired suffixes."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g91_receipts import prob
from g97_nav import probabilities
from g98_audit import actor
from g98_bank import COUNT, HOLD, INDEX, REPS, load
from g98_play import TEST, stamp
from v8_collect import digest

POLICIES = ("practice", "fixed", "early", "full")
CONTRASTS = (
    ("full", "early"),
    ("full", "fixed"),
    ("early", "fixed"),
    ("fixed", "practice"),
    ("search", "practice"),
)


def outcomes(r):
    y = r["returns"]
    if (
        y.shape != (REPS, r["n_classes"], 3)
        or not np.isfinite(y).all()
        or np.any(y < 0)
        or np.any(y > 1)
    ):
        raise ValueError("unexpected legal arms")
    valid = y[:, :, 2].all(1)
    if not valid.any():
        return None
    clear, joy = y[valid, :, :2].mean(0).T
    return np.stack([clear, joy, (clear + joy) / 2], 1)


def describe(rows):
    arms = sum(x["n_classes"] for x in rows)
    usable = [outcomes(x) for x in rows]
    return {
        "openings": len({x["opening"] for x in rows}),
        "menus": len(rows),
        "arms": arms,
        "rollouts": arms * REPS,
        "capped_rollouts": sum(int((x["returns"][:, :, 2] == 0).sum()) for x in rows),
        "excluded_streams": sum(
            int((~x["returns"][:, :, 2].all(1)).sum()) for x in rows
        ),
        "usable": sum(u is not None for u in usable),
        "clear_signal": sum(
            u is not None and bool(np.ptp(u[:, 0]) > 0) for u in usable
        ),
        "signal": sum(u is not None and bool(np.ptp(u[:, 2]) > 0) for u in usable),
    }


def summarize(rows):
    data = [r for r in rows if outcomes(r) is not None]
    if not data or any("edge" in r for r in data):
        raise ValueError("expected raw decisions")
    pay = [outcomes(r) for r in data]
    ps = {k: probabilities(actor(k), data) for k in POLICIES}
    ps["search"] = [prob(r["logits"]) for r in data]
    means = {}
    for k, probs in ps.items():
        scores = defaultdict(list)
        for p, t, r in zip(probs, pay, data, strict=True):
            if not np.isclose(p.sum(), 1):
                raise ValueError("invalid policy")
            scores[r["opening"]].append(p @ t)
        means[k] = np.stack([np.mean(scores[j], 0) for j in sorted(scores)])
    return {
        "openings": len(scores),
        "mean": {k: x.mean(0).tolist() for k, x in means.items()},
        "paired": {
            a + "-" + b: [paired(v) for v in (means[a] - means[b]).T]
            for a, b in CONTRASTS
        },
    }


def replay_gap(rows):
    """Select by two paired continuations, score on the third. Cluster by opening."""
    outcomes_by_opening = defaultdict(list)
    for r in rows:
        y = r["returns"]
        if not y[:, :, 2].all():
            continue
        y = y[:, :, :2]
        for i, hold in enumerate(y):
            clear, joy = np.delete(y, i, axis=0).mean(0).T

            def best(score, hold=hold):
                top = score >= score.max() - 1e-8
                return hold[top].mean(0)

            outcomes_by_opening[r["opening"]].append(
                np.stack([best(clear), best(joy), best(clear + joy), hold.mean(0)])
            )
    if not outcomes_by_opening:
        return {"openings": 0, "menus": 0}
    a = np.stack([np.mean(v, axis=0) for v in outcomes_by_opening.values()])
    return {
        "openings": len(a),
        "menus": sum(map(len, outcomes_by_opening.values())) // REPS,
        "mean": dict(
            zip(("clear", "joy", "joint", "uniform"), a.mean(0).tolist(), strict=True)
        ),
        "joy_vs_clear": [paired(u) for u in (a[:, 1] - a[:, 0]).T],
        "joint_vs_uniform": [paired(u) for u in (a[:, 2] - a[:, 3]).T],
        "joint_vs_clear": [paired(u) for u in (a[:, 2] - a[:, 0]).T],
    }


def study():
    data = {k: load(k) for k in ("train", "hold")}
    out = {
        "source": digest(Path(__file__)),
        "index": digest(INDEX),
        "actors": {k: stamp(k) for k in POLICIES},
        "fields": ["clear", "joy", "average"],
        "heroes": {},
    }
    for h in HEROES:
        parts = {k: [r for r in rows if r["hero"] == h] for k, rows in data.items()}
        known = set(TEST)
        for key, n in (("train", COUNT), ("hold", HOLD)):
            opening = {r["opening"] for r in parts[key]}
            if (
                known & opening
                or len(opening) != n
                or len(parts[key]) != n * 6
                or {(r["opening"], r["act"], r["depth"]) for r in parts[key]}
                != {(s, a, t) for s in opening for a in (1, 2) for t in range(3)}
            ):
                raise ValueError("overlap or missing menus")
            known.update(opening)
        out["heroes"][h] = {}
        for act in (1, 2):
            group = {
                k: [r for r in rows if r["act"] == act] for k, rows in parts.items()
            }
            out["heroes"][h][act] = {
                **{k: describe(rs) for k, rs in group.items()},
                "probe": summarize(group["hold"]),
                "replay_gap": replay_gap(group["hold"]),
            }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        Path("results/graph98-fights.json").write_text(encode(study()) + "\n")
