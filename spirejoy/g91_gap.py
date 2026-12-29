"""Post-hoc test of the graph on informative menus, independent of the stop gate."""

from pathlib import Path

import numpy as np
import torch

from g26_eval import HEROES, encode
from g27_graph import COEFS
from g65_panel import paired
from g81_gate import predict
from g89_stop import late, ordering, signs
from g91_audit import PANEL_FILE, actor, panel
from g91_play import stamp
from v8_collect import digest


def contrast(m, row, raw, assisted):
    take = np.asarray(m["take"], dtype=bool)
    if not np.allclose(raw[~take], assisted[~take], rtol=0, atol=2e-6):
        raise ValueError("unexpected gate drift")
    g = row["edge"][take] @ COEFS["strong"]
    if np.ptp(g) <= 1e-6:
        if not np.allclose(raw, assisted, rtol=0, atol=2e-6):
            raise ValueError("no directional effect expected")
        return None
    a, b = (p[take] / p[take].sum() for p in (raw, assisted))
    trials = np.asarray(m["returns"])[:, take, :2]
    values = trials.mean(axis=2)
    if len(values) != 2 or not np.isfinite(values).all():
        raise ValueError("invalid pairing")
    d = values @ (b - a)
    return {
        "top": int(a.argmax() != b.argmax()),
        "tv": float(abs(b - a).sum() / 2),
        "both_help": int(min(d) > 1e-6),
        "both_hurt": int(max(d) < -1e-6),
        "shift": float(d.mean()),
        "raw_over_uniform": float(values.mean(0) @ a - values.mean()),
    }


def analyze(rows):
    gaps = np.vstack([signs(m) for m, _ in rows])
    n = np.array([r["n_classes"] for _, r in rows])
    data = {"n": len(rows), "actors": {}}
    no_edge = [(m, dict(r, edge=np.zeros_like(r["edge"]))) for m, r in rows]
    for k in ("base", "prior", "shared", "full", "boost"):
        net = actor(k)
        raw = predict(net, no_edge)
        adjusted = predict(net, rows)
        results = [
            contrast(m, r, a, b)
            for (m, r), a, b in zip(rows, raw, adjusted, strict=True)
        ]
        valid = [v for v in results if v is not None]
        skips = np.array(
            [
                p[~np.asarray(m["take"], bool)].sum()
                for (m, _), p in zip(rows, raw, strict=True)
            ]
        )
        data["actors"][k] = {
            "directional": len(valid),
            "stop": ordering(gaps, n, skips),
            **{t: sum(r[t] for r in valid) for t in ("top", "both_help", "both_hurt")},
            **{
                t: paired([r[t] for r in valid])
                for t in ("shift", "raw_over_uniform", "tv")
            },
        }
    return data


if __name__ == "__main__":
    torch.set_num_threads(1)
    result = {
        "source": digest(Path(__file__)),
        "panel": digest(PANEL_FILE),
        "late": digest(Path("runs/g88/late/index.json")),
        "models": {k: stamp(k) for k in ("base", "prior", "shared", "full", "boost")},
        "heroes": {
            h: {"common": analyze(panel(h)), "late": analyze(late(h))} for h in HEROES
        },
    }
    Path("results/graph91-gap.json").write_text(encode(result) + "\n")
