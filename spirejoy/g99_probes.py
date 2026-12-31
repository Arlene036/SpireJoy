"""Separate stopping propensity from discrimination on unseen fork labels."""

from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g98_context as context
import g98_fights as fights
import g99_late as late
from g26_eval import HEROES, encode
from g65_panel import paired
from g69_policy import policy
from g97_nav import probabilities
from g99_audit import actor, corrected
from g99_bank import COUNT, HOLD, INDEX, REPS, load
from g99_play import KEYS, TEST, stamp
from g99_train import target
from v8_collect import digest

POLICIES = ("fixed", "teach", "flat", "full")
PAIRS = (
    ("teach", "fixed"),
    ("flat", "teach"),
    ("full", "flat"),
    ("full", "teach"),
    ("full", "fixed"),
)


def describe(rows):
    return {
        "menus": len(rows),
        "arms": sum(r["n_classes"] for r in rows),
        "runs": REPS * sum(r["n_classes"] for r in rows),
        "wins": int(sum(r["returns"][:, :, 0].sum() for r in rows)),
        "win_signal": sum(int(np.ptp(r["returns"][:, :, 0].mean(0)) > 0) for r in rows),
        "usable": sum(target(r["returns"]) is not None for r in rows),
        "censored": sum(int(not r["returns"][:, :, 2].all()) for r in rows),
    }


def skip_value(r):
    kinds = np.array(r["cls_kind"])
    if (
        (kinds == 18).sum() != 1
        or not (kinds == 17).any()
        or not np.isin(kinds, [17, 18]).all()
    ):
        return None
    s = int(np.flatnonzero(kinds == 18)[0])
    y = r["returns"]
    if not y[:, :, 2].all():
        return None
    v = y[:, :, :2].mean(2)
    return s, v[:, s] - v[:, kinds == 17].mean(1)


def grouped(data):
    return np.stack([np.mean(data[i], axis=0) for i in sorted(data)])


def discrimination(p, d):
    # Compare the stop policy to the same overall rate, adjusted for identical menu size.
    p = np.asarray(p)
    d = np.asarray(d)
    if p.shape != d.shape or not np.isfinite([p, d]).all():
        raise ValueError("unpaired interventions")
    return (p - p.mean()) * d


def test(rows):
    data = [r for r in rows if r["returns"][:, :, 2].all()]
    if any("edge" in r for r in data):
        raise ValueError("unexpected external advice")
    labels = [r["returns"][:, :, :2].mean((0, 2)) for r in data]
    values = [skip_value(r) for r in data]
    skip = defaultdict(list)
    for i, v in enumerate(values):
        if v is not None:
            skip[len(labels[i])].append(i)
    nets = {}
    for k in POLICIES:
        n = actor(k)
        nets[k] = probabilities(lambda b, e, net=n: policy(net, b, e, "split")[0], data)
    means = {}
    gap = defaultdict(list)
    for indices in skip.values():
        for i in indices:
            gap[data[i]["opening"]].append(values[i][1].mean())
    for k, ps in nets.items():
        pay = defaultdict(list)
        for p, y, r in zip(ps, labels, data, strict=True):
            pay[r["opening"]].append(p @ y - y.mean())
        stop = defaultdict(list)
        for ix in skip.values():
            a = [ps[i][values[i][0]] for i in ix]
            d = [values[i][1].mean() for i in ix]
            for i, p, q in zip(ix, a, discrimination(a, d), strict=True):
                stop[data[i]["opening"]].append([p, q])
        means[k] = (grouped(pay), grouped(stop))
    return {
        "complete": len(data),
        "stop_menus": sum(map(len, skip.values())),
        "stop_openings": len(gap),
        "stop_minus_random_card": paired(grouped(gap)),
        "actors": {
            k: {
                "vs_uniform": paired(v),
                "stop": float(x[:, 0].mean()),
                "stop_selection": paired(x[:, 1]),
            }
            for k, (v, x) in means.items()
        },
        "vs_uniform_diff": {
            a + "-" + b: paired(means[a][0] - means[b][0]) for a, b in PAIRS
        },
        "stop_selection_diff": {
            a + "-" + b: paired(means[a][1][:, 1] - means[b][1][:, 1]) for a, b in PAIRS
        },
        "stream_crosscheck": fights.replay_gap(data),
    }


def late_diagnostics():
    # Prior searches over-represent late successes. Keep them out of testing and training.
    data = late.load()
    summary = {}
    for h in HEROES:
        rs = [r for r in data if r["hero"] == h]
        summary[h] = {
            **describe(rs),
            "openings": len({r["opening"] for r in rs}),
            "openings_with_wins": len(
                {r["opening"] for r in rs if r["returns"][:, :, 0].any()}
            ),
            "probe": test(rs),
        }
    return summary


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
                != {(s, a, t) for s in starts for a in (1, 2) for t in (0, 1)}
            ):
                raise ValueError("invalid split")
            used.update(starts)
            for a in (1, 2):
                group = [r for r in data if r["act"] == a]
                out[h].setdefault(a, {})[k] = describe(group)
                if k == "hold":
                    out[h][a]["probe"] = test(group)
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.no_grad():
        out = {
            "source": digest(Path(__file__)),
            "index": digest(INDEX),
            "actors": {k: stamp(k) for k in KEYS},
            "dependencies": {
                s: digest(Path(s))
                for s in (
                    "g98_audit.py",
                    "g98_fights.py",
                    "g98_context.py",
                    "g97_context.py",
                    "g99_audit.py",
                    "g99_bank.py",
                    "g99_late.py",
                    "g99_train.py",
                    "results/graph89-panel.json",
                )
            },
            "menus": study(),
            "restored_third": late_diagnostics(),
            "late_index": digest(late.INDEX),
        }
        with patch.multiple(
            fights,
            actor=actor,
            stamp=stamp,
            TEST=TEST,
            POLICIES=POLICIES,
            CONTRASTS=PAIRS,
        ):
            out["combat"] = fights.study()
        with patch.multiple(context, actor=actor, corrected=corrected, POLICIES=KEYS):
            out["context"] = {h: context.study(h) for h in HEROES}
        Path("results/graph99-probes.json").write_text(encode(out) + "\n")
