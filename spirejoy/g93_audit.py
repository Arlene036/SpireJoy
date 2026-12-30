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
from g93_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest

PROBE = range(228100000, 228100006)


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


def retention(rows, step):
    # These policies see exactly the same held state. Neither receives the graph bias.
    raw = [(m, dict(r, edge=np.zeros_like(r["edge"]))) for m, r in rows]
    a = predict(actor("practice", step), raw)
    b = predict(actor("unplug", step), raw)
    aligned = []
    advantage = []
    tv = []
    flips = 0
    for (m, _), x, y in zip(rows, a, b, strict=True):
        take = np.array(m["take"])
        bias = np.array(m["bias"])[take]
        p = x[take] / x[take].sum()
        q = y[take] / y[take].sum()
        tv.append(float(np.abs(p - q).sum() / 2))
        flips += int(p.argmax() != q.argmax())
        i, j = np.where(bias[:, None] > bias[None, :] + 1e-6)
        if len(i):
            aligned.append(
                float(np.mean((p[i] > p[j]).astype(int) - (q[i] > q[j]).astype(int)))
            )
            advantage.append(float((p - q) @ bias / np.ptp(bias)))
    return {
        "card_flips": flips,
        "card_tv": reference.paired(tv),
        "eligible": len(aligned),
        "alignment": reference.paired(aligned),
        "relative_bias": reference.paired(advantage),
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


def menu(h):
    panels = panel(h)
    with patch.multiple(reference, actor=actor, KEYS=KEYS):
        d = reference.draft(panels)
        c = reference.combat(reference.load_hands(h))

    return {
        "draft": d,
        "combat": c,
        "retention": {str(step): retention(panels, step) for step in (64, 96, 128)},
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
    Path("results/graph93-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:]:
        for k in sys.argv[1:]:
            print(k, validate(k)["groups"], flush=True)
    else:
        main()
