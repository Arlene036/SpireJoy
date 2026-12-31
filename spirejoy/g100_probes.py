"""Test fork targets on another stream, then test transfer on other openings."""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g98_context as context
from g26_eval import HEROES, encode
from g65_panel import paired
from g97_nav import probabilities
from g99_bank import COUNT, HOLD
from g100_audit import actor, corrected
from g100_bank import DRAFT, FIGHT, INDEX, REPS, load
from g100_play import KEYS, NEW, TEST, stamp
from g100_train import utilities, weights
from v8_collect import digest

TOWERS = (FIGHT, DRAFT)
POLICIES = ("fixed", *NEW)
METRICS = ("won", "terminal_joy", "next", "three", "realized")
CONTRASTS = (
    ("full", "fixed"),
    ("full", "terminal"),
    ("full", "soon"),
    ("soon", "terminal"),
)


def metrics(y):
    return np.stack(
        (y[..., 0], y[..., 1], y[..., 2], y[..., 2:5].mean(-1), y[..., 5]), axis=-1
    )


def describe(rows):
    valid = [r for r in rows if r["returns"][:, :, 6].all()]
    out = {
        "menus": len(rows),
        "usable": len(valid),
        "arms": sum(r["n_classes"] for r in rows),
        "runs": REPS * sum(r["n_classes"] for r in rows),
        "wins": int(sum(r["returns"][:, :, 0].sum() for r in rows)),
        "pairs": sum(r["n_classes"] * (r["n_classes"] - 1) // 2 for r in valid),
    }
    for k in NEW:
        w = [weights(utilities(r["returns"], k)) for r in valid]
        out[k] = {
            "ordered": sum(int((q > 0).sum()) for q in w),
            "signal": sum(int(q.any()) for q in w),
            "mean_mass": float(np.mean([float(q.sum()) for q in w])) if w else 0.0,
        }
    return out


def summary(groups):
    """Group both acts and rotations of the same opening before resampling."""
    x = {
        k: np.stack([np.mean(v[s], axis=0) for s in sorted(v)])
        for k, v in groups.items()
    }
    if any(set(v) != set(next(iter(groups.values()))) for v in groups.values()):
        raise ValueError("unpaired openings")

    def summarize(m):
        return {k: paired(a) for k, a in zip(METRICS, m.T, strict=True)}

    return {
        "openings": len(next(iter(x.values()))),
        "over_uniform": {k: summarize(v) for k, v in x.items()},
        "contrasts": {
            a + "-" + b: summarize(x[a] - x[b])
            for a, b in CONTRASTS
            if a in x and b in x
        },
    }


def held(data):
    rows = [r for r in data if r["returns"][:, :, 6].all()]
    if (
        not rows
        or len({r["depth"] for r in rows}) != 1
        or any("edge" in r for r in rows)
    ):
        raise ValueError("invalid comparison")
    streams = defaultdict(lambda: defaultdict(list))
    policies = defaultdict(lambda: defaultdict(list))
    for r in rows:
        y = r["returns"]
        for k in NEW:
            u = utilities(y, k)
            for i, m in enumerate(metrics(y)):
                scores = np.delete(u, i, 0).mean(0)
                top = scores >= scores.max() - 1e-8
                streams[k][r["opening"]].append(m[top].mean(0) - m.mean(0))
    # No search or knowledge-graph offset. No intervention outcome enters the network.
    for k in POLICIES:
        dist = probabilities(actor(k), rows)
        for p, r in zip(dist, rows, strict=True):
            m = metrics(r["returns"]).mean(0)
            policies[k][r["opening"]].append(p @ m - m.mean(0))
    return {
        "menus": len(rows),
        "third_stream": summary(streams),
        "raw_policy": summary(policies),
    }


def study():
    parts = {k: load(k) for k in ("train", "hold")}
    used = set(TEST)
    out = {}
    for h in HEROES:
        out[h] = {}
        for k, n in (("train", COUNT), ("hold", HOLD)):
            data = [r for r in parts[k] if r["hero"] == h]
            starts = {r["opening"] for r in data}
            if (
                len(starts) != n
                or used & starts
                or len(data) != 4 * n
                or {(r["opening"], r["act"], r["depth"]) for r in data}
                != {(s, a, t) for s in starts for a in (1, 2) for t in TOWERS}
            ):
                raise ValueError("invalid split")
            used.update(starts)
            for t in TOWERS:
                rows = [r for r in data if r["depth"] == t]
                info = out[h].setdefault(t, {})
                info[k] = {
                    a: describe([r for r in rows if r["act"] == a]) for a in (1, 2)
                }
                if k == "hold":
                    info["probe"] = held(rows)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with (
        torch.no_grad(),
        patch.multiple(context, actor=actor, corrected=corrected, POLICIES=KEYS),
    ):
        out = {
            "source": digest(Path(__file__)),
            "index": digest(INDEX),
            "actors": {k: stamp(k) for k in KEYS},
            "dependencies": {
                s: digest(Path(s))
                for s in (
                    "g98_audit.py",
                    "g98_context.py",
                    "g97_context.py",
                    "g97_nav.py",
                    "g100_audit.py",
                    "g100_bank.py",
                    "g100_train.py",
                    "results/graph89-panel.json",
                )
            },
            "menus": study(),
            "context": {h: context.study(h) for h in HEROES},
        }
        Path("results/graph100-probes.json").write_text(encode(out) + "\n")
