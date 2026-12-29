"""Verify logits in both towers and measure what remains after removing each advisor."""

import json
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g57_validate import check
from g65_panel import paired
from g69_policy import policy
from g81_gate import predict
from g83_train import read_net
from g88_ablate import zero_head
from g88_fights import PANEL, ROOT
from g88_play import stamp as reference_stamp
from g89_audit import PANEL_FILE, panel
from g89_audit import sample as sample_from
from g89_stop import ordering, signs
from g91_play import ARMS, KEYS, folder, home, settings, stamp
from v8_collect import digest


def sample(k, h, s):
    return sample_from(k, h, s, settings)


def actor(k, step=None):
    cfg = ARMS[k]
    net = read_net(folder(cfg) if step is None else home(cfg.arm) / f"step{step}")
    net.mode = cfg.mode
    net.edges.mul_(cfg.graph)
    return zero_head(net) if k == "search" else net


def validate(k):
    n = actor(k)
    groups = {"draft": [], "combat": [], "other": []}
    for h in HEROES:
        for s in range(224100000, 224100006):
            for tag, r in sample(k, h, s):
                groups[tag].append(r)
    return {
        "actor": stamp(k),
        "groups": {
            t: check(lambda b, e: policy(n, b, e, "split")[0], rs)
            for t, rs in groups.items()
        },
    }


def draft(rows):
    counts = np.array([r["n_classes"] for _, r in rows])
    gaps = np.array([signs(m) for m, _ in rows])
    out = {}
    for k in (*KEYS, "base", "off", "boost"):
        p = predict(actor(k), rows)
        raw = predict(
            actor(k), [(m, dict(r, edge=np.zeros_like(r["edge"]))) for m, r in rows]
        )
        changed = eligible = opposed = opposed_raw = 0
        net_gain = []
        delta_j = []
        delta_clear = []
        delta_top = []
        skips = []
        for x, y, (m, _) in zip(p, raw, rows, strict=True):
            take = np.array(m["take"])
            if not np.allclose(x[~take], y[~take], rtol=0, atol=2e-6):
                raise ValueError("changed gate")
            skips.append(x[~take].sum())
            card = np.array(m["bias"])[take]
            i, j = np.where(card[:, None] > card[None, :] + 1e-6)
            if len(i):
                eligible += len(i)
                opposed += int((x[take][i] < x[take][j] - 1e-7).sum())
                opposed_raw += int((y[take][i] < y[take][j] - 1e-7).sum())
            payoff = np.mean(m["returns"], 0)
            delta_j.append(float((x - y) @ payoff[:, 1]))
            delta_clear.append(float((x - y) @ payoff[:, 2]))
            delta_top.append(int(x.argmax() != y.argmax()))
            net_gain.append(
                float(
                    (y[take] / y[take].sum() - 1 / len(card)) @ payoff[take, :2].mean(1)
                )
            )
            changed += int(x[take].argmax() != y[take].argmax())
        out[k] = {
            "opposed": opposed,
            "opposed_raw": opposed_raw,
            "eligible_pairs": eligible,
            "changed_card": changed,
            "changed": sum(delta_top),
            "joy": paired(delta_j),
            "first_fight": paired(delta_clear),
            "raw_conditional_vs_uniform": paired(net_gain),
            "stop": ordering(gaps, counts, np.array(skips)),
        }
    return {"n": len(rows), "actors": out}


def load_hands(hero):
    reference = json.loads(PANEL.read_text())
    if reference["actor"] != reference_stamp("middle") or reference["code"] != digest(
        Path("g88_fights.py")
    ):
        raise ValueError("combat panel drift")
    rows = []
    for group in reference["heroes"][hero].values():
        for m in group["valid"]:
            p = ROOT / m["file"]
            if digest(p) != m["hash"]:
                raise ValueError("changed capture")
            with np.load(p, allow_pickle=False) as z:
                row = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
            y = row.pop("returns")
            if (
                y.shape != (2, m["options"], 6)
                or not row["is_combat"]
                or not np.isfinite(y).all()
            ):
                raise ValueError("unexpected continuations")
            row["edge"] = np.zeros_like(row["edge"])
            rows.append((y, row))
    return rows


def combat(rows):
    # Shared continuation policies. Unassisted first choice at every checkpoint.
    truth = [trial.mean(0)[:, 0] for trial, _ in rows]
    summary = {}
    for k in KEYS:
        history = {}
        for step in (64, 96, 128):
            p = predict(actor(k, step), rows)
            gains = [float(v @ t - t.mean()) for v, t in zip(p, truth, strict=True)]
            history[step] = {
                "vs_uniform": paired(gains),
                "mean_confidence": float(np.mean([v.max() for v in p])),
                "top": paired(
                    [
                        float(t[v.argmax()] - t.mean())
                        for t, v in zip(truth, p, strict=True)
                    ]
                ),
            }
        summary[k] = history
    return {
        "n": len(rows),
        "live": sum(int(np.ptp(t) > 0) for t in truth),
        "actors": summary,
    }


def main():
    torch.set_num_threads(1)
    out = {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL_FILE),
        "combat": digest(PANEL),
        "heroes": {
            h: {"draft": draft(panel(h)), "combat": combat(load_hands(h))}
            for h in HEROES
        },
        "parity": {k: validate(k) for k in ARMS},
    }
    Path("results/graph91-audit.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main()
