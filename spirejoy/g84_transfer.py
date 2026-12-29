"""Separate policy transfer from graph readout on matched early and later menus."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g65_panel import paired
from g73_probe import summarize
from g83_draft import METRICS, inputs
from g83_late import PANEL, SOURCE
from g84_gate import actor, panel, predict
from g84_play import home, stamp
from v8_collect import digest

PAIRS = (
    ("full", "strict"),
    ("off", "control"),
    ("full", "off"),
    ("off", "bare"),
    ("boost", "full"),
)


def contrast(p, q, take, y):
    """Symmetric marginal and conditional effects of the two policies."""
    if np.sum(~take) != 1 or take.sum() < 2 or y.shape[0] != len(p):
        raise ValueError("expected cards, skip and matched payoffs")
    a, b = p[take], q[take]
    ca, cb = a / a.sum(), b / b.sum()
    gate = (a.sum() - b.sum()) * ((ca + cb) @ y[take] / 2 - y[~take][0])
    rank = (a.sum() + b.sum()) / 2 * ((ca - cb) @ y[take])
    delta = (p - q) @ y
    if not np.allclose(gate + rank, delta, rtol=0, atol=1e-6):
        raise ValueError("incomplete decomposition")
    return {
        "changed": int(p.argmax() != q.argmax()),
        "card_changed": int(ca.argmax() != cb.argmax()),
        "tv": float(np.abs(p - q).sum() / 2),
        "skip": float(b.sum() - a.sum()),
        "joint": float(delta[0]),
        "gate": float(gate[0]),
        "rank": float(rank[0]),
        "joy": float(delta[1]),
        "target": float(delta[2]),
        "win": float(delta[3]),
    }


def timing(p, q, take, y):
    """Split changes into gate movement and value per unit of that movement."""
    ca = p[take] / p[take].sum()
    cb = q[take] / q[take].sum()
    benefit = y[~take][0, 0] - (ca + cb) @ y[take, 0] / 2
    return [p[~take].sum() - q[~take].sum(), benefit]


def timing_stats(rows):
    # Same number of cards throughout, avoids width-induced changes in skip.
    if len(rows) < 2:
        return {"n": len(rows)}
    x = np.array(rows)

    def stat(v):
        d, g = v[..., 0], v[..., 1]
        shift = d.mean(-1) * g.mean(-1)
        gate = (d * g).mean(-1)
        return {
            "delta_skip": d.mean(-1),
            "sd_shift": d.std(-1),
            "mean_gap": g.mean(-1),
            "level": shift,
            "timing": gate - shift,
            "gate": gate,
        }

    rng = np.random.default_rng(8494)
    trials = stat(x[rng.integers(len(x), size=(3000, len(x)))])
    return {
        "n": len(x),
        **{
            k: [float(v), *np.quantile(trials[k], [0.025, 0.975]).tolist()]
            for k, v in stat(x).items()
        },
    }


def compare(items):
    probs = {k: predict(actor(k), items) for k in sorted({k for p in PAIRS for k in p})}
    shifts = defaultdict(list)
    timing_rows = defaultdict(list)
    skip = defaultdict(list)
    for i, (y, r) in enumerate(items):
        take = r["cls_kind"] == 17
        for k, d in probs.items():
            skip[k].append(float(d[i][~take].sum()))
        for a, b in PAIRS:
            if len(take) == 4:
                timing_rows[a + "-" + b].append(
                    timing(probs[a][i], probs[b][i], take, y)
                )
            shifts[a + "-" + b].append(contrast(probs[a][i], probs[b][i], take, y))
    return {
        "n": len(items),
        "timing": {k: timing_stats(v) for k, v in timing_rows.items()},
        "skip": {k: paired(v) for k, v in skip.items()},
        "pairs": {k: summarize(v) for k, v in shifts.items()},
    }


def late(h, ref):
    for hero, s, *_ in inputs():
        if hero != h:
            continue
        f = PANEL / f"{h}-{s}.npz"
        if digest(f) != ref["records"][f.name]:
            raise ValueError("late panel mismatch")
        with np.load(f, allow_pickle=False) as z:
            r = {k: v.item() if v.ndim == 0 else v for k, v in z.items()}
        y = r.pop("outcomes").mean(0)
        if (
            sum(r["cls_kind"] == 18) != 1
            or sum(r["cls_kind"] == 17) < 2
            or not np.isin(r["cls_kind"], [17, 18]).all()
        ):
            continue
        w, j = y[:, METRICS.index("win")], y[:, METRICS.index("joy")]
        yield np.stack([(w + j) / 2, j, y[:, METRICS.index("target")], w], 1), r


def early(h):
    for rec, row in panel(h):
        v = np.array(rec["returns"]).mean(0)
        w, j = v[:, 0], v[:, 1]
        yield np.stack([(w + j) / 2, j, v[:, 5], w], 1), row


def exposure(k):
    # Compare the sampler's card mixture to skip on its OWN visited menus.
    groups = defaultdict(list)
    for line in (home(k) / "train.jsonl").read_text().splitlines():
        batch = json.loads(line)
        for r in batch["outcomes"]:
            mask = np.array(r["kinds"]) == 17
            if mask.sum() < 1 or sum(~mask) != 1 or 18 not in r["kinds"]:
                continue
            z = np.array(r["scores"])
            p = np.exp(z - z.max())
            p /= p.sum()
            q = p[mask] / p[mask].sum()
            y = np.array(r["values"]).reshape(-1, len(p), 6)
            diff = y[:, mask, :2].transpose(0, 2, 1) @ q - y[:, ~mask, :2][:, 0, :]
            pre = batch["step"] <= 64
            other = diff if pre else diff[1:]
            groups[
                "pre" + str((batch["step"] - 1) // 16 + 1) if pre else r["phase"]
            ].append(
                [p[~mask][0], diff[:, 1].mean(), other[:, 1].mean(), other[:, 0].mean()]
            )
    return {
        k: {
            "n": len(a),
            "skip": m[0],
            "joy_all": m[1],
            "joy_alt": m[2] if not k.startswith("pre") else None,
            "win_alt": m[3] if not k.startswith("pre") else None,
        }
        for k, a in groups.items()
        for m in [np.mean(a, axis=0).tolist()]
    }


def main():
    torch.set_num_threads(1)
    ref = json.loads((PANEL / "manifest").read_text())
    if ref["draft"] != digest(SOURCE) or ref["code"] != digest(Path("g83_late.py")):
        raise ValueError("different late panel")
    report = {
        "code": digest(Path(__file__)),
        "late": digest(PANEL / "manifest"),
        "panel": digest(Path("results/graph84-panel.json")),
        "models": {k: stamp(k) for k in sorted({k for p in PAIRS for k in p})},
        "exposure": {k: exposure(k) for k in ("strict", "full", "bare")},
        "early_test": {h: compare(list(early(h))) for h in HEROES},
        "late_recheck": {h: compare(list(late(h, ref))) for h in HEROES},
    }
    Path("results/graph84-transfer.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
