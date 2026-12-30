"""Validate sampling and measure graph use with the external bias removed."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import g91_audit as reference
from g26_eval import HEROES, encode
from g57_validate import check
from g69_policy import policy
from g81_gate import predict
from g83_train import read_net
from g89_audit import panel, sample
from g94_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest

PROBE = range(230100000, 230100006)


def actor(k, step=None):
    cfg = ARMS[k]
    n = read_net(folder(cfg) if step is None else home(cfg.arm) / f"step{step}")
    n.mode = cfg.mode
    n.edges.mul_(cfg.graph)
    return n


def validate(k):
    net = actor(k)
    groups = {t: [] for t in ("combat", "draft", "other")}
    for h in HEROES:
        for s in PROBE:
            for t, r in sample(k, h, s, settings):
                groups[t].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            t: check(lambda b, e: policy(net, b, e, "split")[0], rs)
            for t, rs in groups.items()
        },
    }


def continuation(rows):
    """Intervene at the menu only and hold all later decisions to one policy."""
    y = [np.mean(m["returns"], axis=0) for m, _ in rows]
    x = np.stack(
        [
            np.stack(
                [p @ pay for p, pay in zip(predict(actor(k), rows), y, strict=True)]
            )
            for k in ("full", "practice")
        ]
    )
    d = x[0] - x[1]
    return {
        k: reference.paired(v)
        for k, v in {
            "next": d[:, 2],
            "three": d[:, 4],
            "boss": d[:, 5],
            "joy": d[:, 1],
            "flow": d[:, 7],
        }.items()
    }


def slope(q, bias, pay):
    """Derivative of fixed-menu E[R] w.r.t. graph scale, preserving skip mass."""
    if not (
        q.shape == bias.shape == pay.shape and q.ndim == 1 and 0 < q.sum() <= 1 + 1e-6
    ):
        raise ValueError("invalid card slice")
    centered = bias - np.dot(q, bias) / q.sum()
    return float(np.dot(q * centered, pay) / 0.35)


def tracking(rows, k, steps=(64, 96, 128)):
    """Probe changing card order under a fixed temperature. Never train on agreement."""
    no_graph = [(m, dict(r, edge=np.zeros_like(r["edge"]))) for m, r in rows]
    result = {}
    for step in steps:
        net = actor(k, step)
        live = predict(net, rows)
        raw = predict(net, no_graph)
        trial = []
        for (m, _), p, q in zip(rows, live, raw, strict=True):
            take = np.asarray(m["take"], bool)
            bias = np.asarray(m["bias"])[take]
            a, b = np.where(bias[:, None] > bias[None, :] + 1e-6)
            if not len(a):
                continue
            if not np.allclose(p[~take], q[~take], rtol=0, atol=2e-6):
                raise ValueError("skip mass drift")
            x = p[take] / p[take].sum()
            y = q[take] / q[take].sum()
            order = np.sign(y[a] - y[b])
            z = np.sign(x[a] - x[b])
            pay = np.asarray(m["returns"]).mean(0)[take, 1]
            reward = np.asarray(m["returns"])[:, take, :2].mean(2)
            if reward.shape != (2, len(bias)):
                raise ValueError("incomplete continuation")
            grad = [slope(p[take], bias, r) for r in reward]
            trial.append(
                [
                    (1 + order.mean()) / 2,
                    (1 + z.mean()) / 2,
                    float(x.argmax() != y.argmax()),
                    float((x - y) @ pay),
                    slope(q[take], bias, reward.mean(0)),
                    np.mean(grad),
                    float(min(grad) > 1e-6),
                    float(max(grad) < -1e-6),
                ]
            )
        metrics = np.array(trial)
        if step == steps[0]:
            initial = metrics[:, 0]
        if not len(trial) or not np.isfinite(metrics).all():
            raise ValueError("no matched score differences")
        result[step] = {
            "menus": len(trial),
            "raw": reference.paired(metrics[:, 0]),
            "assisted": reference.paired(metrics[:, 1]),
            "flip": reference.paired(metrics[:, 2]),
            "assisted_J_delta": reference.paired(metrics[:, 3]),
            "slope_off": reference.paired(metrics[:, 4]),
            "slope_on": reference.paired(metrics[:, 5]),
            "both_positive": int(metrics[:, 6].sum()),
            "both_negative": int(metrics[:, 7].sum()),
            "change_raw": reference.paired(metrics[:, 0] - initial),
        }
    return result


def menu(h):
    panels = panel(h)
    with patch.multiple(reference, actor=actor, KEYS=KEYS):
        d = reference.draft(panels)
        c = reference.combat(reference.load_hands(h))

    return {
        "draft": d,
        "tracking": {k: tracking(panels, k) for k in ("wide", "full", "practice")},
        "combat": c,
        "continuation": continuation(panels),
    }


def main():
    out = {
        "source": digest(Path(__file__)),
        "dependencies": {
            str(f): digest(f)
            for f in [
                Path("g91_audit.py"),
                reference.PANEL_FILE,
                reference.PANEL,
            ]
        },
        "parity": {k: validate(k) for k in ARMS},
        "heroes": {h: menu(h) for h in HEROES},
    }
    Path("results/graph94-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]:
        for k in sys.argv[1:]:
            print(k, validate(k)["groups"], flush=True)
    else:
        main()
